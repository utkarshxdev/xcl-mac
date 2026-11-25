//! The console's display planes, composed for the XCL window.
//!
//! A title may present more than one plane in a PresentX: GTA VI as a Series S shows its 3D
//! image at 1920×1080 in plane 0 and its interface at 3840×2160 in plane 1, both over the whole
//! screen. The console's display composes them – each plane's source rectangle scaled to its
//! place on the screen, each over the ones before it with its alpha (premultiplied, as the
//! display planes are). One full-screen triangle does the same into the XCL window's back
//! buffer: the planes are sampled with a linear filter (a 1080p plane under a 2160p one is
//! scaled up as the display scaler would), composed over black, and written opaque.

use std::ffi::c_void;
use std::mem::transmute_copy;

use windows::core::Interface;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

/// Planes one composition takes (a console shows two title planes; more are not drawn).
pub const MAX_PLANES: usize = 4;

/// Root constants: four source rects, four destinations (float4 each), the plane count.
const CONSTANT_WORDS: u32 = 4 * MAX_PLANES as u32 * 2 + 1;

const HLSL: &str = r#"
Texture2D<float4> plane0 : register(t0);
Texture2D<float4> plane1 : register(t1);
Texture2D<float4> plane2 : register(t2);
Texture2D<float4> plane3 : register(t3);
SamplerState linear_clamp : register(s0);

cbuffer Planes : register(b0) {
    float4 src[4]; // the part of each plane shown, 0..1 of its texels: left, top, right, bottom
    float4 dst[4]; // where on the screen, 0..1: left, top, right, bottom
    uint count;
};

struct V {
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
};

V vs_main(uint id : SV_VertexID) {
    V o;
    float2 uv = float2((id << 1) & 2, id & 2);
    o.pos = float4(uv * float2(2, -2) + float2(-1, 1), 0, 1);
    o.uv = uv;
    return o;
}

float4 layer(Texture2D<float4> t, float4 s, float4 d, float2 uv) {
    if (uv.x < d.x || uv.y < d.y || uv.x >= d.z || uv.y >= d.w) {
        return 0;
    }
    float2 f = (uv - d.xy) / max(d.zw - d.xy, 1e-6);
    return t.SampleLevel(linear_clamp, lerp(s.xy, s.zw, f), 0);
}

// premultiplied alpha: the plane over what is under it
float4 over(float4 top, float4 under) {
    return top + (1 - top.a) * under;
}

float4 ps_main(V v) : SV_Target {
    float4 c = float4(0, 0, 0, 1);
    c = over(layer(plane0, src[0], dst[0], v.uv), c);
    if (count > 1) { c = over(layer(plane1, src[1], dst[1], v.uv), c); }
    if (count > 2) { c = over(layer(plane2, src[2], dst[2], v.uv), c); }
    if (count > 3) { c = over(layer(plane3, src[3], dst[3], v.uv), c); }
    return float4(c.rgb, 1);
}
"#;

/// One plane of a present: its resource, the part of it shown (texels: left, top, right,
/// bottom) and where on the screen (0..1: left, top, right, bottom).
pub struct Plane {
    pub res: ID3D12Resource,
    pub src: [f32; 4],
    pub dst: [f32; 4],
}

/// The pipeline that composes planes into a back buffer of one format.
pub struct Composer {
    dev: usize,
    fmt: DXGI_FORMAT,
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    /// SRVs of the planes (shader visible; rewritten for each present – the presenter waits for
    /// the previous one first)
    srvs: ID3D12DescriptorHeap,
    rtvs: ID3D12DescriptorHeap,
    inc: usize,
}

// D3D12 objects are free-threaded
unsafe impl Send for Composer {}

/// The format a plane is read with: its typeless and sRGB forms as their UNORM one (the bytes
/// go to the window as they are, as a copy would take them).
fn view_format(f: DXGI_FORMAT) -> DXGI_FORMAT {
    super::present::swap_format(f).unwrap_or(f)
}

impl Composer {
    /// The composer for back buffers of format `fmt` on `dev`.
    pub unsafe fn new(dev: &ID3D12Device, fmt: DXGI_FORMAT) -> Result<Composer, String> {
        let vs = crate::gpu::recomp::dxc::compile(HLSL, "vs_main", "vs_6_0", &[])?;
        let ps = crate::gpu::recomp::dxc::compile(HLSL, "ps_main", "ps_6_0", &[])?;
        let range = D3D12_DESCRIPTOR_RANGE {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
            NumDescriptors: MAX_PLANES as u32,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: 0,
        };
        let params = [
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 { DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE { NumDescriptorRanges: 1, pDescriptorRanges: &range } },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
            },
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER_0 { Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: CONSTANT_WORDS } },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
            },
        ];
        let sampler = D3D12_STATIC_SAMPLER_DESC {
            Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
            AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            MipLODBias: 0.0,
            MaxAnisotropy: 1,
            ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
            BorderColor: D3D12_STATIC_BORDER_COLOR_TRANSPARENT_BLACK,
            MinLOD: 0.0,
            MaxLOD: f32::MAX,
            ShaderRegister: 0,
            RegisterSpace: 0,
            ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
        };
        let desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            NumStaticSamplers: 1,
            pStaticSamplers: &sampler,
            Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        let mut blob = None;
        D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1_0, &mut blob, None).map_err(|e| format!("serialize the plane composer's root signature: {e}"))?;
        let blob = blob.ok_or("no root signature blob for the plane composer")?;
        let root: ID3D12RootSignature = dev
            .CreateRootSignature(0, std::slice::from_raw_parts(blob.GetBufferPointer().cast(), blob.GetBufferSize()))
            .map_err(|e| format!("create the plane composer's root signature: {e}"))?;
        let mut pd = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            pRootSignature: transmute_copy(&root),
            VS: D3D12_SHADER_BYTECODE { pShaderBytecode: vs.as_ptr() as _, BytecodeLength: vs.len() },
            PS: D3D12_SHADER_BYTECODE { pShaderBytecode: ps.as_ptr() as _, BytecodeLength: ps.len() },
            SampleMask: u32::MAX,
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            NumRenderTargets: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        pd.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
        pd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
        pd.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
        pd.RasterizerState.DepthClipEnable = true.into();
        pd.RTVFormats[0] = fmt;
        let pso: ID3D12PipelineState = dev.CreateGraphicsPipelineState(&pd).map_err(|e| format!("create the plane composer's pipeline: {e}"))?;
        let srvs: ID3D12DescriptorHeap = dev
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: MAX_PLANES as u32,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .map_err(|e| format!("the plane composer's SRV heap: {e}"))?;
        let rtvs: ID3D12DescriptorHeap = dev
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV, NumDescriptors: 1, ..Default::default() })
            .map_err(|e| format!("the plane composer's RTV heap: {e}"))?;
        let inc = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        Ok(Composer { dev: dev.as_raw() as usize, fmt, root, pso, srvs, rtvs, inc })
    }

    /// Made for back buffers of `fmt` on `dev`.
    pub fn fits(&self, dev: &ID3D12Device, fmt: DXGI_FORMAT) -> bool {
        self.dev == dev.as_raw() as usize && self.fmt == fmt
    }

    /// Records into `list` the composition of `planes` (bottom first) into `target` (`w`×`h`,
    /// in the RENDER_TARGET state). The planes are read from the COMMON state the console's
    /// PresentX leaves them in (implicitly promoted, as the single plane's copy is).
    pub unsafe fn record(&self, dev: &ID3D12Device, list: &ID3D12GraphicsCommandList, target: &ID3D12Resource, w: u32, h: u32, planes: &[Plane]) {
        let cpu = self.srvs.GetCPUDescriptorHandleForHeapStart();
        let mut constants = [0u32; CONSTANT_WORDS as usize];
        for k in 0..MAX_PLANES {
            let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + k * self.inc };
            let plane = planes.get(k);
            let format = plane.map_or(DXGI_FORMAT_R8G8B8A8_UNORM, |p| view_format(p.res.GetDesc().Format));
            let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, PlaneSlice: 0, ResourceMinLODClamp: 0.0 } },
            };
            dev.CreateShaderResourceView(plane.map(|p| &p.res), Some(&desc), at);
            if let Some(p) = plane {
                let d = p.res.GetDesc();
                let (pw, ph) = ((d.Width as f32).max(1.0), (d.Height as f32).max(1.0));
                let src = [p.src[0] / pw, p.src[1] / ph, p.src[2] / pw, p.src[3] / ph];
                for j in 0..4 {
                    constants[4 * k + j] = src[j].to_bits();
                    constants[4 * MAX_PLANES + 4 * k + j] = p.dst[j].to_bits();
                }
            }
        }
        constants[8 * MAX_PLANES] = planes.len().min(MAX_PLANES) as u32;
        let rtv = self.rtvs.GetCPUDescriptorHandleForHeapStart();
        dev.CreateRenderTargetView(target, None, rtv);
        list.SetGraphicsRootSignature(&self.root);
        list.SetDescriptorHeaps(&[Some(self.srvs.clone())]);
        list.SetGraphicsRootDescriptorTable(0, self.srvs.GetGPUDescriptorHandleForHeapStart());
        list.SetGraphicsRoot32BitConstants(1, CONSTANT_WORDS, constants.as_ptr() as *const c_void, 0);
        list.SetPipelineState(&self.pso);
        list.OMSetRenderTargets(1, Some(&rtv), false, None);
        list.RSSetViewports(&[D3D12_VIEWPORT { TopLeftX: 0.0, TopLeftY: 0.0, Width: w as f32, Height: h as f32, MinDepth: 0.0, MaxDepth: 1.0 }]);
        list.RSSetScissorRects(&[RECT { left: 0, top: 0, right: w as i32, bottom: h as i32 }]);
        list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        list.DrawInstanced(3, 1, 0, 0);
    }
}

/// A plane's source rect from the title's (texels, as i32: left, top, right, bottom) – the
/// whole resource when there is none or it is empty or outside it.
pub fn source_rect(rect: Option<[i32; 4]>, w: u64, h: u64) -> [f32; 4] {
    let full = [0.0, 0.0, w as f32, h as f32];
    let Some([l, t, r, b]) = rect else { return full };
    if l < 0 || t < 0 || r <= l || b <= t || r as u64 > w || b as u64 > h {
        return full;
    }
    [l as f32, t as f32, r as f32, b as f32]
}

/// A plane's place on the screen from the title's (0..1: left, top, right, bottom) – the whole
/// screen when there is none or it is not a sane rectangle.
pub fn destination(rect: Option<[f32; 4]>) -> [f32; 4] {
    let full = [0.0, 0.0, 1.0, 1.0];
    let Some([l, t, r, b]) = rect else { return full };
    let sane = [l, t, r, b].iter().all(|v| v.is_finite() && (-1.0..=2.0).contains(v)) && r > l && b > t;
    if sane {
        [l, t, r, b]
    } else {
        full
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plane_rects() {
        assert_eq!(source_rect(Some([0, 0, 1920, 1080]), 1920, 1080), [0.0, 0.0, 1920.0, 1080.0]);
        assert_eq!(source_rect(Some([0, 0, 1280, 720]), 1920, 1080), [0.0, 0.0, 1280.0, 720.0]); // dynamic resolution
        assert_eq!(source_rect(Some([0, 0, 4000, 1080]), 1920, 1080), [0.0, 0.0, 1920.0, 1080.0]);
        assert_eq!(source_rect(Some([10, 10, 5, 20]), 1920, 1080), [0.0, 0.0, 1920.0, 1080.0]);
        assert_eq!(source_rect(None, 3840, 2160), [0.0, 0.0, 3840.0, 2160.0]);
        assert_eq!(destination(Some([0.0, 0.0, 1.0, 1.0])), [0.0, 0.0, 1.0, 1.0]);
        assert_eq!(destination(Some([0.25, 0.25, 0.75, 0.75])), [0.25, 0.25, 0.75, 0.75]);
        assert_eq!(destination(Some([f32::NAN, 0.0, 1.0, 1.0])), [0.0, 0.0, 1.0, 1.0]);
        assert_eq!(destination(Some([0.0, 0.0, 0.0, 1.0])), [0.0, 0.0, 1.0, 1.0]);
        assert_eq!(destination(None), [0.0, 0.0, 1.0, 1.0]);
        assert_eq!(CONSTANT_WORDS, 33);
    }
}
