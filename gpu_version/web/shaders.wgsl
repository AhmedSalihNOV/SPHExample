// SPHExampleGPU Live WebGPU Shaders
// - 3D depth-accurate sphere impostors (analytical normal + @builtin(frag_depth))
// - 2D crisp anti-aliased shaded discs
// - GPU-side Tait/mDBC pressure EOS, velocity, density, elevation, type & group colormaps
// - Axis-aligned 3D/2D slice clipping & Bayer-dithered cutaway walls
// - Wireframe overlays (domain bbox, floor grid, damping zones, floating bodies)
// - Instanced occupied SPH cell-grid wireframes

struct Particle {
    pos: vec3<f32>,
    rho: f32,
    vel: vec3<f32>,
    packedMeta: u32, // bits 0..7 = ParticleType, bits 8..23 = GroupMarker
};

struct Uniforms {
    viewMat: mat4x4<f32>,      // 0..64
    projMat: mat4x4<f32>,      // 64..128
    viewProj: mat4x4<f32>,     // 128..192
    // x = baseRadius, y = wallRadiusScale, z = cellEdge, w = wallDitherLevel (0..1)
    renderParams: vec4<f32>,   // 192..208
    // x = minVal, y = maxVal, z = fluidOpacity, w = pointSharpness
    colorParams: vec4<f32>,    // 208..224
    // x = rho0, y = c0, z = gamma, w = pBg
    eosParams: vec4<f32>,      // 224..240
    // xyz = clipMin, w = pad
    clipMin: vec4<f32>,        // 240..256
    // xyz = clipMax, w = pad
    clipMax: vec4<f32>,        // 256..272
    // x = typeMask, y = colorField, z = colormapId, w = optionBits
    // optionBits: bit0=is3D, bit1=clonedWallP, bit2=shaded2D, bit3=ghostWalls, bit4=clipEnabled, bit5=highlightWallsNeutral
    flags: vec4<u32>,          // 272..288
    // xyz = view-space key light direction, w = ambientBoost
    lightParams: vec4<f32>,    // 288..304
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> particles: array<Particle>;
@group(0) @binding(2) var<storage, read> gridCells: array<vec4<f32>>;

// -----------------------------------------------------------------------------
// Scientific Colormaps (analytical polynomial / piecewise-smooth fits)
// -----------------------------------------------------------------------------
fn colormap_turbo(t_in: f32) -> vec3<f32> {
    let t = clamp(t_in, 0.0, 1.0);
    let r = clamp(0.13572138 + t * (4.61539260 + t * (-42.66032258 + t * (132.13108234 + t * (-152.94239396 + t * 59.28637943)))), 0.0, 1.0);
    let g = clamp(0.09140261 + t * (2.19418839 + t * (4.84296658 + t * (-14.18503333 + t * (4.27729857 + t * 2.82956604)))), 0.0, 1.0);
    let b = clamp(0.10667330 + t * (12.64194608 + t * (-60.58204836 + t * (110.36276771 + t * (-89.90310912 + t * 27.34824973)))), 0.0, 1.0);
    return vec3<f32>(r, g, b);
}

fn colormap_ocean(t_in: f32) -> vec3<f32> {
    let t = clamp(t_in, 0.0, 1.0);
    let c0 = vec3<f32>(0.03, 0.12, 0.30);
    let c1 = vec3<f32>(0.04, 0.34, 0.58);
    let c2 = vec3<f32>(0.08, 0.64, 0.78);
    let c3 = vec3<f32>(0.55, 0.89, 0.96);
    let c4 = vec3<f32>(0.96, 0.99, 1.00);
    if (t < 0.25) {
        return mix(c0, c1, t * 4.0);
    } else if (t < 0.55) {
        return mix(c1, c2, (t - 0.25) / 0.30);
    } else if (t < 0.85) {
        return mix(c2, c3, (t - 0.55) / 0.30);
    }
    return mix(c3, c4, (t - 0.85) / 0.15);
}

fn colormap_viridis(t_in: f32) -> vec3<f32> {
    let t = clamp(t_in, 0.0, 1.0);
    let c0 = vec3<f32>(0.267, 0.005, 0.329);
    let c1 = vec3<f32>(0.254, 0.265, 0.530);
    let c2 = vec3<f32>(0.164, 0.471, 0.558);
    let c3 = vec3<f32>(0.135, 0.659, 0.518);
    let c4 = vec3<f32>(0.478, 0.821, 0.318);
    let c5 = vec3<f32>(0.993, 0.906, 0.144);
    let x = t * 5.0;
    if (x < 1.0) { return mix(c0, c1, x); }
    if (x < 2.0) { return mix(c1, c2, x - 1.0); }
    if (x < 3.0) { return mix(c2, c3, x - 2.0); }
    if (x < 4.0) { return mix(c3, c4, x - 3.0); }
    return mix(c4, c5, x - 4.0);
}

fn colormap_plasma(t_in: f32) -> vec3<f32> {
    let t = clamp(t_in, 0.0, 1.0);
    let c0 = vec3<f32>(0.050, 0.030, 0.528);
    let c1 = vec3<f32>(0.417, 0.001, 0.658);
    let c2 = vec3<f32>(0.693, 0.165, 0.565);
    let c3 = vec3<f32>(0.881, 0.392, 0.383);
    let c4 = vec3<f32>(0.988, 0.653, 0.211);
    let c5 = vec3<f32>(0.940, 0.975, 0.131);
    let x = t * 5.0;
    if (x < 1.0) { return mix(c0, c1, x); }
    if (x < 2.0) { return mix(c1, c2, x - 1.0); }
    if (x < 3.0) { return mix(c2, c3, x - 2.0); }
    if (x < 4.0) { return mix(c3, c4, x - 3.0); }
    return mix(c4, c5, x - 4.0);
}

fn colormap_coolwarm(t_in: f32) -> vec3<f32> {
    let t = clamp(t_in, 0.0, 1.0);
    let c0 = vec3<f32>(0.230, 0.299, 0.754);
    let c1 = vec3<f32>(0.553, 0.690, 0.996);
    let c2 = vec3<f32>(0.865, 0.865, 0.865);
    let c3 = vec3<f32>(0.957, 0.604, 0.482);
    let c4 = vec3<f32>(0.706, 0.016, 0.150);
    let x = t * 4.0;
    if (x < 1.0) { return mix(c0, c1, x); }
    if (x < 2.0) { return mix(c1, c2, x - 1.0); }
    if (x < 3.0) { return mix(c2, c3, x - 2.0); }
    return mix(c3, c4, x - 3.0);
}

fn colormap_inferno(t_in: f32) -> vec3<f32> {
    let t = clamp(t_in, 0.0, 1.0);
    let c0 = vec3<f32>(0.001, 0.000, 0.014);
    let c1 = vec3<f32>(0.258, 0.039, 0.406);
    let c2 = vec3<f32>(0.578, 0.148, 0.404);
    let c3 = vec3<f32>(0.865, 0.317, 0.226);
    let c4 = vec3<f32>(0.988, 0.645, 0.040);
    let c5 = vec3<f32>(0.988, 0.998, 0.645);
    let x = t * 5.0;
    if (x < 1.0) { return mix(c0, c1, x); }
    if (x < 2.0) { return mix(c1, c2, x - 1.0); }
    if (x < 3.0) { return mix(c2, c3, x - 2.0); }
    if (x < 4.0) { return mix(c3, c4, x - 3.0); }
    return mix(c4, c5, x - 4.0);
}

fn sample_colormap(id: u32, t: f32) -> vec3<f32> {
    switch (id) {
        case 0u: { return colormap_turbo(t); }
        case 1u: { return colormap_ocean(t); }
        case 2u: { return colormap_viridis(t); }
        case 3u: { return colormap_plasma(t); }
        case 4u: { return colormap_coolwarm(t); }
        default: { return colormap_inferno(t); }
    }
}

fn categorical_type_color(ptype: u32) -> vec3<f32> {
    switch (ptype) {
        case 1u: { return vec3<f32>(0.15, 0.65, 0.96); } // Fluid (azure)
        case 2u: { return vec3<f32>(0.42, 0.48, 0.57); } // Fixed (slate steel)
        case 3u: { return vec3<f32>(0.98, 0.68, 0.18); } // Moving (amber)
        case 4u: { return vec3<f32>(0.95, 0.38, 0.32); } // Floating (coral)
        case 5u: { return vec3<f32>(0.78, 0.36, 0.92); } // Frozen (violet)
        default: { return vec3<f32>(0.75, 0.75, 0.75); }
    }
}

fn categorical_group_color(group_id: u32) -> vec3<f32> {
    let idx = group_id % 10u;
    switch (idx) {
        case 0u: { return vec3<f32>(0.38, 0.45, 0.56); }
        case 1u: { return vec3<f32>(0.46, 0.53, 0.62); }
        case 2u: { return vec3<f32>(0.13, 0.64, 0.95); }
        case 3u: { return vec3<f32>(0.96, 0.62, 0.16); }
        case 4u: { return vec3<f32>(0.20, 0.80, 0.56); }
        case 5u: { return vec3<f32>(0.95, 0.36, 0.42); }
        case 6u: { return vec3<f32>(0.68, 0.44, 0.96); }
        case 7u: { return vec3<f32>(0.96, 0.82, 0.24); }
        case 8u: { return vec3<f32>(0.18, 0.82, 0.84); }
        default: { return vec3<f32>(0.96, 0.48, 0.74); }
    }
}

fn compute_pressure(rho: f32, ptype: u32, cloned_wall: bool) -> f32 {
    let rho0 = max(u.eosParams.x, 1e-6);
    let c0 = u.eosParams.y;
    let gamma = u.eosParams.z;
    let p_bg = u.eosParams.w;
    let is_pb = (ptype == 2u) || (ptype == 3u) || (ptype == 4u);
    if (cloned_wall && is_pb) {
        return c0 * c0 * (rho - rho0) + p_bg;
    }
    let ratio = max(rho / rho0, 0.01);
    let p = (c0 * c0 * rho0 / gamma) * (pow(ratio, gamma) - 1.0);
    return p + p_bg;
}

// 4x4 Bayer threshold matrix for smooth MSAA screen-door ghost walls
fn bayer4(px: vec2<f32>) -> f32 {
    let x = u32(px.x) & 3u;
    let y = u32(px.y) & 3u;
    let idx = y * 4u + x;
    var m = array<f32, 16>(
         0.0,  8.0,  2.0, 10.0,
        12.0,  4.0, 14.0,  6.0,
         3.0, 11.0,  1.0,  9.0,
        15.0,  7.0, 13.0,  5.0
    );
    return (m[idx] + 0.5) / 16.0;
}

// -----------------------------------------------------------------------------
// 1. Particle Billboard Sphere / Disc Pipeline
// -----------------------------------------------------------------------------
struct ParticleVSOut {
    @builtin(position) clipPos: vec4<f32>,
    @location(0) localUV: vec2<f32>,
    @location(1) viewCenter: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) radius: f32,
    @location(4) @interpolate(flat) ptype: u32,
};

@vertex
fn vs_particle(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> ParticleVSOut {
    var out: ParticleVSOut;
    let p = particles[iid];
    let ptype = p.packedMeta & 0xffu;
    let group_id = (p.packedMeta >> 8u) & 0xffffu;

    let typeMask = u.flags.x;
    let colorField = u.flags.y;
    let cmapId = u.flags.z;
    let opts = u.flags.w;
    let is3D = (opts & 1u) != 0u;
    let clonedWallP = (opts & 2u) != 0u;
    let ghostWalls = (opts & 8u) != 0u;
    let clipEnabled = (opts & 16u) != 0u;
    let neutralWalls = (opts & 32u) != 0u;

    // Visibility bit test (ptype 1..5 -> bit 1..5)
    var visible = ((typeMask >> ptype) & 1u) != 0u;

    // Axis-aligned slice clipping
    if (visible && clipEnabled) {
        if (p.pos.x < u.clipMin.x || p.pos.x > u.clipMax.x ||
            p.pos.y < u.clipMin.y || p.pos.y > u.clipMax.y ||
            (is3D && (p.pos.z < u.clipMin.z || p.pos.z > u.clipMax.z))) {
            visible = false;
        }
    }

    if (!visible) {
        out.clipPos = vec4<f32>(2.0, 2.0, 2.0, 1.0); // cull off-screen
        out.localUV = vec2<f32>(0.0);
        out.viewCenter = vec3<f32>(0.0);
        out.color = vec3<f32>(0.0);
        out.radius = 0.0;
        out.ptype = ptype;
        return out;
    }

    // Quad corners for 2 triangles (6 vertices)
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0,  1.0),
    );
    let corner = corners[vid];

    var radius = u.renderParams.x;
    let isFixedWall = (ptype == 2u);
    if (isFixedWall) {
        radius *= u.renderParams.y;
        if (ghostWalls) {
            radius *= 0.65;
        }
    }

    // Evaluate color directly on GPU
    var col = vec3<f32>(0.2, 0.7, 0.95);
    if (colorField == 7u) {
        col = categorical_type_color(ptype);
    } else if (colorField == 8u) {
        col = categorical_group_color(group_id);
    } else if (neutralWalls && isFixedWall) {
        col = vec3<f32>(0.36, 0.43, 0.52);
    } else {
        var val = 0.0;
        switch (colorField) {
            case 0u: { val = length(p.vel); }
            case 1u: { val = compute_pressure(p.rho, ptype, clonedWallP); }
            case 2u: { val = p.rho; }
            case 3u: { val = p.vel.x; }
            case 4u: { val = p.vel.y; }
            case 5u: { val = p.vel.z; }
            case 6u: { val = select(p.pos.y, p.pos.z, is3D); }
            default: { val = length(p.vel); }
        }
        let denom = max(u.colorParams.y - u.colorParams.x, 1e-12);
        let t = (val - u.colorParams.x) / denom;
        col = sample_colormap(cmapId, t);
    }

    // Subtle distinct tint for Moving/Floating boundaries when neutralWalls is active
    if (neutralWalls && colorField < 7u) {
        if (ptype == 3u) {
            col = vec3<f32>(0.94, 0.66, 0.22);
        } else if (ptype == 4u) {
            col = mix(col, vec3<f32>(0.96, 0.46, 0.34), 0.35);
        } else if (ptype == 5u) {
            col = vec3<f32>(0.78, 0.36, 0.92);
        }
    }

    // Slight layer Z offset in 2D so Fluid/Floating render cleanly over Fixed
    var worldPos = p.pos;
    if (!is3D) {
        var layerZ = 0.0;
        if (ptype == 1u) { layerZ = 0.002 * radius; }
        else if (ptype == 3u) { layerZ = 0.003 * radius; }
        else if (ptype == 4u) { layerZ = 0.004 * radius; }
        worldPos = vec3<f32>(p.pos.x, p.pos.y, layerZ);
    }

    let viewCenter4 = u.viewMat * vec4<f32>(worldPos, 1.0);
    let viewCenter = viewCenter4.xyz;
    // Slight padding (1.06x) ensures anti-aliased edge never clips on quad border
    let pad = 1.06;
    let quadViewPos = vec4<f32>(viewCenter.xy + corner * (radius * pad), viewCenter.z, 1.0);

    out.clipPos = u.projMat * quadViewPos;
    out.localUV = corner * pad;
    out.viewCenter = viewCenter;
    out.color = col;
    out.radius = radius;
    out.ptype = ptype;
    return out;
}

struct ParticleFSOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

@fragment
fn fs_particle(in: ParticleVSOut) -> ParticleFSOut {
    let r2 = dot(in.localUV, in.localUV);
    if (r2 > 1.0) {
        discard;
    }

    let opts = u.flags.w;
    let is3D = (opts & 1u) != 0u;
    let shaded2D = (opts & 4u) != 0u;
    let ghostWalls = (opts & 8u) != 0u;

    // Ordered Bayer transparency for Ghost Walls mode
    if (ghostWalls && in.ptype == 2u) {
        let thresh = bayer4(in.clipPos.xy);
        if (thresh > u.renderParams.w) {
            discard;
        }
    }

    let nz = sqrt(max(0.0, 1.0 - r2));
    let normal = vec3<f32>(in.localUV.x, in.localUV.y, nz);

    var litColor = in.color;
    var outDepth = in.clipPos.z;

    if (is3D) {
        // Exact sphere surface point in view space for true depth sorting
        let surfView = in.viewCenter + normal * in.radius;
        let surfClip = u.projMat * vec4<f32>(surfView, 1.0);
        outDepth = clamp(surfClip.z / surfClip.w, 0.0, 1.0);

        // Two-light studio shading + subtle rim highlight
        let keyDir = normalize(u.lightParams.xyz);
        let fillDir = normalize(vec3<f32>(-0.6, -0.3, 0.7));
        let ndlKey = max(dot(normal, keyDir), 0.0);
        let ndlFill = max(dot(normal, fillDir), 0.0);
        let hemi = 0.5 + 0.5 * normal.y;

        let ambient = mix(0.24, 0.38, hemi) * u.lightParams.w;
        let diffuse = 0.68 * ndlKey + 0.22 * ndlFill;

        // Wet specular on fluid particles; matte on walls
        let halfVec = normalize(keyDir + vec3<f32>(0.0, 0.0, 1.0));
        let specPow = select(18.0, 42.0, in.ptype == 1u);
        let specStrength = select(0.06, 0.24, in.ptype == 1u);
        let spec = pow(max(dot(normal, halfVec), 0.0), specPow) * specStrength;

        // Subtle fresnel edge lift so overlapping fluid particles stay distinguishable
        let rim = pow(1.0 - nz, 2.4) * select(0.05, 0.14, in.ptype == 1u);

        litColor = in.color * (ambient + diffuse) + vec3<f32>(spec + rim * 0.55);
    } else if (shaded2D) {
        let keyDir = normalize(vec3<f32>(0.35, 0.55, 0.76));
        let ndl = max(dot(normal, keyDir), 0.0);
        let shade = 0.52 + 0.48 * ndl;
        let rimDark = mix(0.86, 1.0, smoothstep(0.0, 0.35, nz));
        litColor = in.color * shade * rimDark;
        // Slight depth convexity so discs layer nicely
        let surfView = in.viewCenter + vec3<f32>(0.0, 0.0, nz * in.radius * 0.25);
        let surfClip = u.projMat * vec4<f32>(surfView, 1.0);
        outDepth = clamp(surfClip.z / surfClip.w, 0.0, 1.0);
    } else {
        // Flat scientific disc with crisp subtle outline
        let edgeFactor = smoothstep(0.0, 0.22, nz);
        litColor = in.color * mix(0.78, 1.0, edgeFactor);
    }

    // Subtle gamma-safe clamp
    litColor = clamp(litColor, vec3<f32>(0.0), vec3<f32>(1.0));

    var out: ParticleFSOut;
    out.color = vec4<f32>(litColor, 1.0);
    out.depth = outDepth;
    return out;
}

// -----------------------------------------------------------------------------
// 2. Wireframe Line Pipeline (domain bbox, floor grid, axes, damping, floating)
// -----------------------------------------------------------------------------
struct LineVSOut {
    @builtin(position) clipPos: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_line(
    @location(0) pos: vec3<f32>,
    @location(1) color: vec4<f32>,
) -> LineVSOut {
    var out: LineVSOut;
    out.clipPos = u.viewProj * vec4<f32>(pos, 1.0);
    out.color = color;
    return out;
}

@fragment
fn fs_line(in: LineVSOut) -> @location(0) vec4<f32> {
    return in.color;
}

// -----------------------------------------------------------------------------
// 3. Instanced Occupied SPH Cell-Grid Wireframe Pipeline
// -----------------------------------------------------------------------------
@vertex
fn vs_grid_cell(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> LineVSOut {
    let center = gridCells[iid].xyz;
    let h = 0.5 * u.renderParams.z;
    let is3D = (u.flags.w & 1u) != 0u;

    var offset = vec3<f32>(0.0);
    if (is3D) {
        // 12 edges = 24 vertices of unit cube [-1, 1]^3
        var cubeLines = array<vec3<f32>, 24>(
            // Bottom face (z = -1)
            vec3<f32>(-1.0, -1.0, -1.0), vec3<f32>( 1.0, -1.0, -1.0),
            vec3<f32>( 1.0, -1.0, -1.0), vec3<f32>( 1.0,  1.0, -1.0),
            vec3<f32>( 1.0,  1.0, -1.0), vec3<f32>(-1.0,  1.0, -1.0),
            vec3<f32>(-1.0,  1.0, -1.0), vec3<f32>(-1.0, -1.0, -1.0),
            // Top face (z = +1)
            vec3<f32>(-1.0, -1.0,  1.0), vec3<f32>( 1.0, -1.0,  1.0),
            vec3<f32>( 1.0, -1.0,  1.0), vec3<f32>( 1.0,  1.0,  1.0),
            vec3<f32>( 1.0,  1.0,  1.0), vec3<f32>(-1.0,  1.0,  1.0),
            vec3<f32>(-1.0,  1.0,  1.0), vec3<f32>(-1.0, -1.0,  1.0),
            // Vertical edges
            vec3<f32>(-1.0, -1.0, -1.0), vec3<f32>(-1.0, -1.0,  1.0),
            vec3<f32>( 1.0, -1.0, -1.0), vec3<f32>( 1.0, -1.0,  1.0),
            vec3<f32>( 1.0,  1.0, -1.0), vec3<f32>( 1.0,  1.0,  1.0),
            vec3<f32>(-1.0,  1.0, -1.0), vec3<f32>(-1.0,  1.0,  1.0),
        );
        offset = cubeLines[vid] * h;
    } else {
        // 4 edges = 8 vertices of unit square in XY plane, slightly above 2D particle layers
        var sqLines = array<vec3<f32>, 8>(
            vec3<f32>(-1.0, -1.0, 0.0), vec3<f32>( 1.0, -1.0, 0.0),
            vec3<f32>( 1.0, -1.0, 0.0), vec3<f32>( 1.0,  1.0, 0.0),
            vec3<f32>( 1.0,  1.0, 0.0), vec3<f32>(-1.0,  1.0, 0.0),
            vec3<f32>(-1.0,  1.0, 0.0), vec3<f32>(-1.0, -1.0, 0.0),
        );
        let z2d = 0.01 * max(u.renderParams.x, 1e-4);
        offset = sqLines[vid % 8u] * h + vec3<f32>(0.0, 0.0, z2d);
    }

    var out: LineVSOut;
    out.clipPos = u.viewProj * vec4<f32>(center + offset, 1.0);
    out.color = vec4<f32>(0.22, 0.74, 0.96, select(0.55, 0.28, is3D));
    return out;
}

@fragment
fn fs_grid_cell(in: LineVSOut) -> @location(0) vec4<f32> {
    return in.color;
}
