// FloodVision scene component: a dependency-free WebGL2 viewer plus the dashboard built around it.
// Every value drawn here comes from the analysis payload built in ui_components.py.

const ICONS = {
    swipe: '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="m9 7-5 5 5 5M15 7l5 5-5 5"/></svg>',
    reset: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12a9 9 0 1 0 3-6.700L3 8"/><path d="M3 3v5h5"/></svg>',
    plus: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M12 5v14M5 12h14"/></svg>',
    minus: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M5 12h14"/></svg>',
    orbit: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="12" rx="10" ry="4"/><circle cx="12" cy="12" r="2.500" fill="currentColor"/></svg>',
    tone: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="9"/><path d="M12 3a9 9 0 0 1 0 18z" fill="currentColor"/></svg>',
    camera: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 8h3l2-3h6l2 3h3a1 1 0 0 1 1 1v10a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V9a1 1 0 0 1 1-1z"/><circle cx="12" cy="13.500" r="3.500"/></svg>',
    export: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 15V3M7 8l5-5 5 5M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4"/></svg>',
    arrow: '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12h14M13 6l6 6-6 6"/></svg>',
    water: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.200" stroke-linecap="round"><path d="M3 9c2.500-2.400 5-2.400 7.500 0s5 2.400 7.500 0M3 15c2.500-2.400 5-2.400 7.500 0s5 2.400 7.500 0"/></svg>',
    cloud: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.200" stroke-linejoin="round"><path d="M7 18a4 4 0 0 1-.700-7.900A6 6 0 0 1 18 11a3.500 3.500 0 0 1-.500 7z"/></svg>',
    layers: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.200" stroke-linejoin="round"><path d="m12 3 9 5-9 5-9-5z"/><path d="m3 14 9 5 9-5"/></svg>',
};

const CLASS_INFO = [
    { name: 'Water', color: '#3f7de8' },
    { name: 'Higher risk', color: '#d91f36' },
    { name: 'Moderate', color: '#c28a00' },
    { name: 'Lower risk', color: '#0f9d8a' },
    { name: 'No data', color: '#9aa0aa' },
];

const esc = (value) => String(value ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const reducedMotion = () => window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const pct = (v) => (v == null ? '—' : `${Number(v).toFixed(1)}%`);

// ---------------------------------------------------------------------------
// Matrix helpers
// ---------------------------------------------------------------------------
function perspective(fovy, aspect, near, far) {
    const f = 1 / Math.tan(fovy / 2);
    const nf = 1 / (near - far);
    return [f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0];
}
function lookAt(e, c, u) {
    let z = [e[0] - c[0], e[1] - c[1], e[2] - c[2]];
    const zl = Math.hypot(...z); z = z.map((v) => v / zl);
    let x = [u[1] * z[2] - u[2] * z[1], u[2] * z[0] - u[0] * z[2], u[0] * z[1] - u[1] * z[0]];
    const xl = Math.hypot(...x) || 1; x = x.map((v) => v / xl);
    const y = [z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]];
    return [x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0,
        -(x[0] * e[0] + x[1] * e[1] + x[2] * e[2]), -(y[0] * e[0] + y[1] * e[1] + y[2] * e[2]), -(z[0] * e[0] + z[1] * e[1] + z[2] * e[2]), 1];
}
function mul(a, b) {
    const o = new Array(16);
    for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
        o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
    }
    return o;
}
function invert(m) {
    const [a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33] = m;
    const b00 = a00 * a11 - a01 * a10, b01 = a00 * a12 - a02 * a10, b02 = a00 * a13 - a03 * a10, b03 = a01 * a12 - a02 * a11;
    const b04 = a01 * a13 - a03 * a11, b05 = a02 * a13 - a03 * a12, b06 = a20 * a31 - a21 * a30, b07 = a20 * a32 - a22 * a30;
    const b08 = a20 * a33 - a23 * a30, b09 = a21 * a32 - a22 * a31, b10 = a21 * a33 - a23 * a31, b11 = a22 * a33 - a23 * a32;
    const det = 1 / (b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06);
    return [(a11 * b11 - a12 * b10 + a13 * b09) * det, (a02 * b10 - a01 * b11 - a03 * b09) * det, (a31 * b05 - a32 * b04 + a33 * b03) * det, (a22 * b04 - a21 * b05 - a23 * b03) * det,
        (a12 * b08 - a10 * b11 - a13 * b07) * det, (a00 * b11 - a02 * b08 + a03 * b07) * det, (a32 * b02 - a30 * b05 - a33 * b01) * det, (a20 * b05 - a22 * b02 + a23 * b01) * det,
        (a10 * b10 - a11 * b08 + a13 * b06) * det, (a01 * b08 - a00 * b10 - a03 * b06) * det, (a30 * b04 - a31 * b02 + a33 * b00) * det, (a21 * b02 - a20 * b04 - a23 * b00) * det,
        (a11 * b07 - a10 * b09 - a12 * b06) * det, (a00 * b09 - a01 * b07 + a02 * b06) * det, (a31 * b01 - a30 * b03 - a32 * b00) * det, (a20 * b03 - a21 * b01 + a22 * b00) * det];
}
const transform = (m, p) => {
    const w = m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15];
    return [(m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12]) / w, (m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13]) / w, (m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14]) / w, w];
};

// ---------------------------------------------------------------------------
// Shaders
// ---------------------------------------------------------------------------
const VS = `#version 300 es
in vec2 aXZ; in vec2 aUV; in float aH; in vec2 aG; in float aWall;
uniform mat4 uVP; uniform float uRelief; uniform float uBase;
out vec2 vUv; out float vWall; out vec3 vN;
void main() {
    float y = aWall > 1.5 ? uBase : aH * uRelief;
    vec3 p = vec3(aXZ.x, y, aXZ.y);
    vUv = aUV;
    vWall = aWall > 1.5 ? 0.0 : (aWall > 0.5 ? 1.0 : -1.0);
    vN = normalize(vec3(-aG.x * uRelief, 1.0, -aG.y * uRelief));
    gl_Position = uVP * vec4(p, 1.0);
}`;

const FS = `#version 300 es
precision highp float;
in vec2 vUv; in float vWall; in vec3 vN;
uniform sampler2D uA; uniform sampler2D uB; uniform sampler2D uD; uniform sampler2D uE;
uniform int uKind; uniform int uOverlayMode; uniform int uFocus; uniform int uScanAxis; uniform int uMarkSide;
uniform float uGrade; uniform float uOverlay; uniform float uTh; uniform float uSwipe; uniform float uScan;
uniform float uL1; uniform float uL2; uniform float uRelief;
out vec4 o;

const vec3 C_WATER = vec3(0.247, 0.49, 0.91);
const vec3 C_HIGH = vec3(0.851, 0.122, 0.212);
const vec3 C_MOD = vec3(0.761, 0.541, 0.0);
const vec3 C_LOW = vec3(0.059, 0.616, 0.541);
const vec3 C_ACCENT = vec3(0.851, 0.122, 0.212);

vec3 grade(vec3 c) {
    float l = dot(c, vec3(0.299, 0.587, 0.114));
    float g = pow(smoothstep(0.03, 0.82, l), 1.28);
    vec3 mono = mix(vec3(0.028, 0.03, 0.035), vec3(0.95, 0.955, 0.97), g);
    return mix(c, mono, uGrade);
}
float edge(float v, float at) {
    float d = abs(v - at) / max(fwidth(v), 1e-4);
    return 1.0 - smoothstep(0.55, 1.5, d);
}

void main() {
    if (vWall > -0.5) {
        // Slab side: light grey with a coloured rim at the surface.
        float rim = pow(clamp(vWall, 0.0, 1.0), 3.0);
        vec3 col = mix(vec3(0.72, 0.74, 0.77), C_ACCENT, rim * 0.85);
        o = vec4(col, 1.0);
        return;
    }
    vec2 px = vec2(textureSize(uD, 0));
    vec4 d = texture(uD, vUv);
    vec3 col;
    bool leftSide = uSwipe >= 0.0 && vUv.x < uSwipe;
    bool hasSwipe = uSwipe >= 0.0;

    if (uKind == 0) {
        vec3 sat = texture(uA, vUv).rgb;
        col = (leftSide) ? sat : grade(sat);
        float light = 0.62 + 0.62 * clamp(dot(vN, normalize(vec3(-0.5, 0.72, 0.42))), 0.0, 1.0);
        col *= mix(1.0, light, smoothstep(0.0, 0.05, uRelief));
        if (!leftSide) {
            float cls = floor(texelFetch(uD, ivec2(vUv * px), 0).b * 255.0 / 60.0 + 0.5);
            float wEdge = edge(d.b, 0.12);
            if (uOverlayMode == 1) {
                // Water takes a cool tint so the risk signal stays the loudest thing on the map.
                float land = smoothstep(0.06, 0.2, d.b);
                col = mix(col, col * 0.7 + C_WATER * 0.3, (1.0 - land) * uOverlay);
                float over = (d.r - uTh) / max(1.0 - uTh, 0.02);
                float t = smoothstep(0.0, 0.035, over) * land;
                vec3 heat = mix(vec3(0.95, 0.45, 0.42), vec3(0.8, 0.05, 0.14), clamp(over * 1.5, 0.0, 1.0));
                col = mix(col, heat, t * uOverlay * (0.52 + 0.4 * clamp(over, 0.0, 1.0)));
                float field = texture(uE, vUv).r;
                float vein = edge(field, uTh);
                float halo = (1.0 - smoothstep(0.0, 0.024, abs(field - uTh))) * 0.26;
                col = mix(col, C_ACCENT, clamp(vein * 0.95 + halo, 0.0, 1.0) * uOverlay * land);
            } else if (uOverlayMode == 2) {
                if (cls < 3.5) {
                    vec3 c = cls < 0.5 ? C_WATER : (cls < 1.5 ? C_HIGH : (cls < 2.5 ? C_MOD : C_LOW));
                    col = mix(col, c, 0.6 * uOverlay);
                    col = mix(col, vec3(0.62, 0.8, 1.0), wEdge * 0.6 * uOverlay);
                }
            }
            if (uFocus >= 0) {
                float inside = abs(cls - float(uFocus)) < 0.5 ? 1.0 : 0.0;
                float l = dot(col, vec3(0.3, 0.59, 0.11));
                col = mix(vec3(l) * 0.35 + 0.55, col, inside);
            }
        }
    } else {
        col = grade(leftSide ? texture(uA, vUv).rgb : texture(uB, vUv).rgb);
        bool show = uMarkSide == 0 ? (!hasSwipe || leftSide) : (uMarkSide == 1 ? (!hasSwipe || !leftSide) : true);
        if (show) {
            if (uKind == 1) {
                float cloud = smoothstep(0.3, 0.7, d.r) * uL1;
                float shadow = smoothstep(0.3, 0.7, d.g) * uL2;
                col = mix(col, vec3(0.54, 0.86, 1.0), cloud * 0.5 * uOverlay);
                col = mix(col, vec3(0.5, 0.42, 1.0), shadow * 0.62 * uOverlay);
                col = mix(col, vec3(0.86, 0.97, 1.0), edge(d.r, 0.5) * uL1 * uOverlay);
                col = mix(col, vec3(0.74, 0.68, 1.0), edge(d.g, 0.5) * uL2 * uOverlay);
            } else {
                float change = smoothstep(0.3, 0.7, d.r) * uL1;
                float excluded = smoothstep(0.3, 0.7, d.g) * uL2;
                float hatch = step(0.5, fract((gl_FragCoord.x + gl_FragCoord.y) / 9.0));
                col = mix(col, vec3(0.62), excluded * hatch * 0.6 * uOverlay);
                col = mix(col, C_ACCENT, change * 0.52 * uOverlay);
                col = mix(col, C_ACCENT, edge(d.r, 0.5) * uL1 * uOverlay * 0.9);
            }
        }
    }
    if (uScanAxis >= 0) {
        float v = uScanAxis == 0 ? vUv.x : vUv.y;
        float w = max(fwidth(v), 1e-4);
        float line = 1.0 - smoothstep(0.6, 1.6, abs(v - uScan) / w);
        float glow = exp(-abs(v - uScan) * 60.0) * 0.22;
        col = mix(col, C_ACCENT, clamp(line * 0.92 + glow, 0.0, 1.0));
    }
    o = vec4(col, 1.0);
}`;

const GROUND_VS = `#version 300 es
in vec2 aP; uniform mat4 uVP; uniform float uY; out vec2 vP;
void main() { vP = aP; gl_Position = uVP * vec4(aP.x, uY, aP.y, 1.0); }`;

const GROUND_FS = `#version 300 es
precision highp float;
in vec2 vP; uniform vec2 uHalf; uniform float uAlpha; out vec4 o;
void main() {
    vec2 q = abs(vP) - uHalf;
    float sd = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0);
    float red = exp(-max(sd, 0.0) * 14.0) * 0.14;
    float dark = exp(-max(sd, 0.0) * 6.0) * 0.26;
    vec3 c = vec3(0.85, 0.12, 0.21) * red + vec3(0.09, 0.1, 0.13) * dark;
    float a = clamp(dark + red, 0.0, 1.0) * uAlpha;
    o = vec4(c * uAlpha, a);
}`;

function compile(gl, vs, fs) {
    const make = (type, src) => {
        const s = gl.createShader(type);
        gl.shaderSource(s, src);
        gl.compileShader(s);
        if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
        return s;
    };
    const p = gl.createProgram();
    gl.attachShader(p, make(gl.VERTEX_SHADER, vs));
    gl.attachShader(p, make(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    const u = new Proxy({}, { get: (t, k) => (k in t ? t[k] : (t[k] = gl.getUniformLocation(p, k))) });
    return { p, u };
}

function loadImage(src) {
    return new Promise((resolve, reject) => {
        const img = new Image();
        img.onload = () => resolve(img);
        img.onerror = reject;
        img.src = src;
    });
}

// ---------------------------------------------------------------------------
// Scene renderer
// ---------------------------------------------------------------------------
const FOV = 0.56;
const RELIEF = 0.24;
const BASE_Y = -0.055;
const FLAT_PITCH = Math.PI / 2 - 0.0015;
const TILT_YAW = 0.3;
const TILT_PITCH = 0.84;
const ORBIT_SWING = 0.2;
const PAD_TOP = 22;
const PAD_BOTTOM = 82;

class Scene {
    constructor(view, opts) {
        this.view = view;
        this.opts = opts;
        this.canvas = document.createElement('canvas');
        this.canvas.tabIndex = 0;
        this.canvas.setAttribute('role', 'application');
        this.canvas.setAttribute('aria-label', opts.ariaLabel || 'Interactive scene viewer');
        view.appendChild(this.canvas);
        this.gl = this.canvas.getContext('webgl2', { antialias: true, alpha: true, premultipliedAlpha: true, preserveDrawingBuffer: false });
        this.ok = !!this.gl;
        this.u = {
            grade: opts.grade ?? 0, overlay: 1, th: 0.85, swipe: -1, scan: 0.5, scanAxis: -1, focus: -1,
            overlayMode: 1, l1: 1, l2: 1, relief: 0, kind: 0, markSide: 2,
        };
        this.cur = { yaw: 0, pitch: FLAT_PITCH, dist: 3, tx: 0, tz: 0, relief: 0, grade: this.u.grade };
        this.goal = { ...this.cur };
        this.fit = 3;
        this.dirty = true;
        this.autoOrbit = false;
        this.t0 = performance.now();
        this.listeners = [];
        if (!this.ok) return;
        const gl = this.gl;
        this.prog = compile(gl, VS, FS);
        this.ground = compile(gl, GROUND_VS, GROUND_FS);
        gl.enable(gl.DEPTH_TEST);
        gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
        this.tex = {};
        this.aniso = gl.getExtension('EXT_texture_filter_anisotropic');
        this.bindEvents();
        this.ro = new ResizeObserver(() => { this.resize(); this.dirty = true; });
        this.ro.observe(view);
        this.io = new IntersectionObserver((e) => { this.visible = e[0].isIntersecting; if (this.visible) this.kick(); }, { threshold: 0 });
        this.io.observe(view);
        this.visible = true;
        this.resize();
        this.kick();
    }

    on(target, ev, fn, o) {
        target.addEventListener(ev, fn, o);
        this.listeners.push(() => target.removeEventListener(ev, fn, o));
    }

    dispose() {
        this.dead = true;
        if (this.raf) cancelAnimationFrame(this.raf);
        this.listeners.forEach((off) => off());
        if (this.ro) this.ro.disconnect();
        if (this.io) this.io.disconnect();
        const lose = this.gl && this.gl.getExtension('WEBGL_lose_context');
        if (lose) lose.loseContext();
    }

    uploadTexture(slot, img, mipmap, filter) {
        const gl = this.gl;
        if (this.tex[slot]) gl.deleteTexture(this.tex[slot]);
        const t = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, t);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, img);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter || gl.LINEAR);
        if (mipmap) {
            gl.generateMipmap(gl.TEXTURE_2D);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
            if (this.aniso) gl.texParameterf(gl.TEXTURE_2D, this.aniso.TEXTURE_MAX_ANISOTROPY_EXT, 8);
        } else {
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        }
        this.tex[slot] = t;
    }

    async setData(cfg) {
        const token = (this.loadToken = (this.loadToken || 0) + 1);
        const [imgA, imgB, imgD, imgE] = await Promise.all([loadImage(cfg.a), cfg.b ? loadImage(cfg.b) : null, loadImage(cfg.d), loadImage(cfg.e || cfg.d)]);
        if (this.dead || token !== this.loadToken) return;
        this.u.kind = cfg.kindId;
        this.cfg = cfg;
        // CPU copy of the data layer, for the mesh and for pointer readouts.
        const off = document.createElement('canvas');
        off.width = imgD.naturalWidth; off.height = imgD.naturalHeight;
        const c2 = off.getContext('2d', { willReadFrequently: true, colorSpace: 'srgb' });
        c2.drawImage(imgD, 0, 0);
        const raw = c2.getImageData(0, 0, off.width, off.height);
        this.data = { w: off.width, h: off.height, px: raw.data };
        this.uploadTexture('a', imgA, true);
        this.uploadTexture('b', imgB || imgA, true);
        this.uploadTexture('d', imgD, false);
        this.uploadTexture('e', imgE, false);
        this.imgA = imgA;
        const w = imgA.naturalWidth, h = imgA.naturalHeight;
        const m = Math.max(w, h);
        this.half = [w / m, h / m];
        this.buildMesh(!!cfg.relief);
        this.computeFit();
        this.loaded = true;
        this.opts.onReady && this.opts.onReady();
        this.dirty = true;
        this.kick();
    }

    sample(u, v, ch) {
        const d = this.data;
        const x = clamp(Math.floor(u * d.w), 0, d.w - 1), y = clamp(Math.floor(v * d.h), 0, d.h - 1);
        return d.px[(y * d.w + x) * 4 + ch];
    }

    heightAt(u, v) {
        const d = this.data;
        const fx = clamp(u, 0, 1) * (d.w - 1), fy = clamp(v, 0, 1) * (d.h - 1);
        const x0 = Math.floor(fx), y0 = Math.floor(fy), x1 = Math.min(x0 + 1, d.w - 1), y1 = Math.min(y0 + 1, d.h - 1);
        const a = fx - x0, b = fy - y0;
        const g = (x, y) => d.px[(y * d.w + x) * 4 + 1];
        return ((g(x0, y0) * (1 - a) + g(x1, y0) * a) * (1 - b) + (g(x0, y1) * (1 - a) + g(x1, y1) * a) * b) / 255;
    }

    buildMesh(withRelief) {
        const gl = this.gl;
        const [ax, az] = this.half;
        const long = withRelief ? 320 : 2;
        const nx = Math.max(2, Math.round(long * ax)), nz = Math.max(2, Math.round(long * az));
        const stride = 8;
        const perim = 2 * (nx + nz) + 4;
        const verts = new Float32Array((nx * nz + perim * 2) * stride);
        const h = (u, v) => (withRelief ? this.heightAt(u, v) : 0);
        let i = 0;
        const eps = 1 / Math.max(nx, nz);
        const push = (u, v, wall) => {
            const x = (u * 2 - 1) * ax, z = (v * 2 - 1) * az;
            const hv = h(u, v);
            const gx = withRelief ? (h(u + eps, v) - h(u - eps, v)) / (4 * eps * ax) : 0;
            const gz = withRelief ? (h(u, v + eps) - h(u, v - eps)) / (4 * eps * az) : 0;
            verts.set([x, z, u, v, hv, gx, gz, wall], i * stride);
            i++;
        };
        for (let r = 0; r < nz; r++) for (let c = 0; c < nx; c++) push(c / (nx - 1), r / (nz - 1), 0);
        const idx = [];
        for (let r = 0; r < nz - 1; r++) for (let c = 0; c < nx - 1; c++) {
            const a = r * nx + c, b = a + 1, d = a + nx, e = d + 1;
            idx.push(a, d, b, b, d, e);
        }
        // Slab walls around the perimeter.
        const ring = [];
        for (let c = 0; c < nx; c++) ring.push([c / (nx - 1), 0]);
        for (let r = 1; r < nz; r++) ring.push([1, r / (nz - 1)]);
        for (let c = nx - 2; c >= 0; c--) ring.push([c / (nx - 1), 1]);
        for (let r = nz - 2; r >= 0; r--) ring.push([0, r / (nz - 1)]);
        const wallStart = i;
        ring.forEach(([u, v]) => { push(u, v, 1); push(u, v, 2); });
        for (let k = 0; k < ring.length - 1; k++) {
            const a = wallStart + k * 2, b = a + 1, c = a + 2, d = a + 3;
            idx.push(a, b, c, c, b, d);
        }
        if (this.vao) { gl.deleteVertexArray(this.vao); gl.deleteBuffer(this.vbo); gl.deleteBuffer(this.ibo); }
        this.vao = gl.createVertexArray();
        gl.bindVertexArray(this.vao);
        this.vbo = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, this.vbo);
        gl.bufferData(gl.ARRAY_BUFFER, verts.subarray(0, i * stride), gl.STATIC_DRAW);
        const bytes = stride * 4;
        const attr = (name, size, off) => {
            const loc = gl.getAttribLocation(this.prog.p, name);
            if (loc < 0) return;
            gl.enableVertexAttribArray(loc);
            gl.vertexAttribPointer(loc, size, gl.FLOAT, false, bytes, off * 4);
        };
        attr('aXZ', 2, 0); attr('aUV', 2, 2); attr('aH', 1, 4); attr('aG', 2, 5); attr('aWall', 1, 7);
        this.ibo = gl.createBuffer();
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.ibo);
        gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array(idx), gl.STATIC_DRAW);
        this.count = idx.length;
        gl.bindVertexArray(null);

        const P = 1.1;
        const gv = new Float32Array([-ax - P, -az - P, ax + P, -az - P, -ax - P, az + P, ax + P, az + P]);
        if (!this.gvao) {
            this.gvao = gl.createVertexArray();
            gl.bindVertexArray(this.gvao);
            this.gvbo = gl.createBuffer();
            gl.bindBuffer(gl.ARRAY_BUFFER, this.gvbo);
            const loc = gl.getAttribLocation(this.ground.p, 'aP');
            gl.enableVertexAttribArray(loc);
            gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
            gl.bindVertexArray(null);
        }
        gl.bindBuffer(gl.ARRAY_BUFFER, this.gvbo);
        gl.bufferData(gl.ARRAY_BUFFER, gv, gl.STATIC_DRAW);
    }

    // Distance at which the plate fits the free space between side panels.
    computeFit() {
        if (!this.half) return;
        const rect = this.view.getBoundingClientRect();
        const width = Math.max(rect.width, 80), height = Math.max(rect.height, 80);
        const free = Math.max(this.opts.freeWidth ? this.opts.freeWidth() : width, 80);
        const [ax, az] = this.half;
        const fx = (free / width) * 0.94;
        const fy = Math.max(0.2, (height - PAD_TOP - PAD_BOTTOM) / height);
        this.yShift = (PAD_BOTTOM - PAD_TOP) / height;
        const asp = width / height;
        const fits = (dist, yaw, pitch, rel) => {
            const { vp } = this.camera({ yaw, pitch, dist, tx: 0, tz: 0, relief: rel }, asp, 0);
            for (const x of [-ax, ax]) for (const z of [-az, az]) for (const y of [rel, BASE_Y]) {
                const p = transform(vp, [x, y, z]);
                if (p[3] <= 0 || Math.abs(p[0]) > fx || Math.abs(p[1]) > fy) return false;
            }
            return true;
        };
        const solve = (yaw, pitch, rel) => {
            let lo = 0.4, hi = 60;
            for (let i = 0; i < 22; i++) {
                const mid = (lo + hi) / 2;
                if (fits(mid, yaw, pitch, rel)) hi = mid; else lo = mid;
            }
            return hi;
        };
        this.fitFlat = solve(0, FLAT_PITCH, 0);
        // Covers the whole slow-orbit sweep, so the plate never drifts under a panel.
        this.fitTilt = Math.max(solve(TILT_YAW - ORBIT_SWING, TILT_PITCH, RELIEF), solve(TILT_YAW + ORBIT_SWING, TILT_PITCH, RELIEF));
    }

    pose(mode, animate = true) {
        this.mode = mode;
        this.computeFit();
        if (mode === 'relief') {
            Object.assign(this.goal, { yaw: TILT_YAW, pitch: TILT_PITCH, dist: this.fitTilt, tx: 0, tz: 0, relief: RELIEF });
        } else {
            Object.assign(this.goal, { yaw: 0, pitch: FLAT_PITCH, dist: this.fitFlat, tx: 0, tz: 0, relief: 0 });
        }
        if (!animate || reducedMotion()) Object.assign(this.cur, this.goal);
        this.kick();
    }

    focusOn(u, v, zoom = 0.7) {
        const [ax, az] = this.half;
        this.goal.tx = (u * 2 - 1) * ax;
        this.goal.tz = (v * 2 - 1) * az;
        this.goal.dist = (this.mode === 'relief' ? this.fitTilt : this.fitFlat) * zoom;
        this.setAutoOrbit(false);
        if (reducedMotion()) Object.assign(this.cur, this.goal);
        this.kick();
    }

    setAutoOrbit(on) {
        this.autoOrbit = on && !reducedMotion();
        this.opts.onOrbit && this.opts.onOrbit(this.autoOrbit);
        this.kick();
    }

    kick() { this.dirty = true; if (!this.raf && !this.dead) this.raf = requestAnimationFrame((t) => this.frame(t)); }

    resize() {
        const r = this.view.getBoundingClientRect();
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const w = Math.max(1, Math.round(r.width * dpr)), h = Math.max(1, Math.round(r.height * dpr));
        if (this.canvas.width !== w || this.canvas.height !== h) { this.canvas.width = w; this.canvas.height = h; }
        this.computeFit();
        if (this.mode && !this.userZoomed) this.goal.dist = this.mode === 'relief' ? this.fitTilt : this.fitFlat;
    }

    camera(c, asp, shift) {
        const cp = Math.cos(c.pitch), sp = Math.sin(c.pitch), sy = Math.sin(c.yaw), cy = Math.cos(c.yaw);
        const target = [c.tx, c.relief * 0.25, c.tz];
        const eye = [target[0] + c.dist * sy * cp, target[1] + c.dist * sp, target[2] + c.dist * cy * cp];
        const up = [-sy * sp, cp, -cy * sp];
        const near = Math.max(0.02, c.dist * 0.05);
        const vp = mul(perspective(FOV, asp, near, c.dist * 8 + 8), lookAt(eye, target, up));
        // Screen-space nudge that centres the plate in the area above the dock.
        return { vp: shift ? mul([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, shift, 0, 1], vp) : vp, eye };
    }

    matrices() {
        return this.camera(this.cur, this.canvas.width / Math.max(1, this.canvas.height), this.yShift || 0);
    }

    frame(t) {
        this.raf = null;
        if (this.dead || !this.loaded || !this.visible) { this.lastT = 0; return; }
        const c = this.cur, g = this.goal;
        let moving = false;
        const dt = Math.min(0.25, (t - (this.lastT || t - 16)) / 1000);
        this.lastT = t;
        const damp = 1 - Math.exp(-dt * 8);
        for (const k of Object.keys(g)) {
            if (k === 'grade') continue;
            const d = g[k] - c[k];
            if (Math.abs(d) > 1e-4) { c[k] += d * damp; moving = true; } else c[k] = g[k];
        }
        const dg = this.u.grade - c.grade;
        if (Math.abs(dg) > 1e-3) { c.grade += dg * damp; moving = true; } else c.grade = this.u.grade;
        if (this.autoOrbit && this.mode === 'relief') {
            g.yaw = TILT_YAW + Math.sin((t - this.t0) / 9000) * ORBIT_SWING;
            moving = true;
        }
        if (this.dirty || moving) {
            this.draw();
            this.dirty = false;
        }
        if (moving) this.raf = requestAnimationFrame((n) => this.frame(n));
        else this.lastT = 0;
    }

    draw() {
        const gl = this.gl;
        const u = this.u;
        gl.viewport(0, 0, this.canvas.width, this.canvas.height);
        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
        const { vp } = this.matrices();
        this.vp = vp;
        this.ivp = invert(vp);

        // Soft glow and contact shadow under the plate.
        const rel = clamp(this.cur.relief / RELIEF, 0, 1);
        if (rel > 0.01) {
            gl.useProgram(this.ground.p);
            gl.depthMask(false);
            gl.enable(gl.BLEND);
            gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
            gl.uniformMatrix4fv(this.ground.u.uVP, false, vp);
            gl.uniform1f(this.ground.u.uY, BASE_Y - 0.002);
            gl.uniform2f(this.ground.u.uHalf, this.half[0], this.half[1]);
            gl.uniform1f(this.ground.u.uAlpha, rel);
            gl.bindVertexArray(this.gvao);
            gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
            gl.disable(gl.BLEND);
            gl.depthMask(true);
        }

        gl.useProgram(this.prog.p);
        const P = this.prog.u;
        gl.uniformMatrix4fv(P.uVP, false, vp);
        gl.uniform1f(P.uRelief, this.cur.relief);
        gl.uniform1f(P.uBase, rel > 0.01 ? BASE_Y * rel : -0.0001);
        gl.uniform1f(P.uGrade, this.cur.grade);
        gl.uniform1f(P.uOverlay, u.overlay);
        gl.uniform1f(P.uTh, u.th);
        gl.uniform1f(P.uSwipe, u.swipe);
        gl.uniform1f(P.uScan, u.scan);
        gl.uniform1f(P.uL1, u.l1);
        gl.uniform1f(P.uL2, u.l2);
        gl.uniform1i(P.uKind, u.kind);
        gl.uniform1i(P.uOverlayMode, u.overlayMode);
        gl.uniform1i(P.uFocus, u.focus);
        gl.uniform1i(P.uScanAxis, u.scanAxis);
        gl.uniform1i(P.uMarkSide, u.markSide);
        [['a', P.uA], ['b', P.uB], ['d', P.uD], ['e', P.uE]].forEach(([k, loc], i) => {
            gl.activeTexture(gl.TEXTURE0 + i);
            gl.bindTexture(gl.TEXTURE_2D, this.tex[k]);
            gl.uniform1i(loc, i);
        });
        gl.bindVertexArray(this.vao);
        gl.drawElements(gl.TRIANGLES, this.count, gl.UNSIGNED_INT, 0);
        gl.bindVertexArray(null);
        this.opts.onDraw && this.opts.onDraw();
    }

    // World point on the current surface to CSS pixels inside the view.
    project(u, v) {
        if (!this.vp) return null;
        const [ax, az] = this.half;
        const y = (this.data && this.cfg.relief ? this.heightAt(u, v) : 0) * this.cur.relief;
        const p = transform(this.vp, [(u * 2 - 1) * ax, y, (v * 2 - 1) * az]);
        const r = this.canvas.getBoundingClientRect();
        return { x: (p[0] * 0.5 + 0.5) * r.width, y: (0.5 - p[1] * 0.5) * r.height, ok: p[3] > 0 };
    }

    // Ray-march the height field under the pointer. Returns image coordinates or null.
    pick(clientX, clientY) {
        if (!this.ivp) return null;
        const r = this.canvas.getBoundingClientRect();
        const nx = ((clientX - r.left) / r.width) * 2 - 1, ny = 1 - ((clientY - r.top) / r.height) * 2;
        const near = transform(this.ivp, [nx, ny, -1]), far = transform(this.ivp, [nx, ny, 1]);
        const dir = [far[0] - near[0], far[1] - near[1], far[2] - near[2]];
        const [ax, az] = this.half;
        const rel = this.cur.relief;
        const toUV = (x, z) => [(x / ax + 1) / 2, (z / az + 1) / 2];
        if (Math.abs(dir[1]) < 1e-6) return null;
        const t0 = (rel - near[1]) / dir[1], t1 = (0 - near[1]) / dir[1];
        let found = null;
        if (rel < 1e-3) {
            found = toUV(near[0] + dir[0] * t1, near[2] + dir[2] * t1);
        } else {
            const steps = 72;
            for (let i = 0; i <= steps; i++) {
                const tt = t0 + ((t1 - t0) * i) / steps;
                const x = near[0] + dir[0] * tt, y = near[1] + dir[1] * tt, z = near[2] + dir[2] * tt;
                const [u, v] = toUV(x, z);
                if (u < 0 || u > 1 || v < 0 || v > 1) continue;
                if (y <= this.heightAt(u, v) * rel) { found = [u, v]; break; }
            }
            if (!found) found = toUV(near[0] + dir[0] * t1, near[2] + dir[2] * t1);
        }
        if (found[0] < 0 || found[0] > 1 || found[1] < 0 || found[1] > 1) return null;
        return found;
    }

    bindEvents() {
        const cv = this.canvas;
        let drag = null;
        const pointers = new Map();
        let pinch = 0;
        this.on(cv, 'pointerdown', (e) => {
            pointers.set(e.pointerId, [e.clientX, e.clientY]);
            cv.setPointerCapture(e.pointerId);
            cv.focus({ preventScroll: true });
            this.setAutoOrbit(false);
            const panMode = e.shiftKey || e.button === 2 || this.mode !== 'relief';
            const swipe = this.u.swipe >= 0 && !e.shiftKey && e.button === 0;
            drag = { x: e.clientX, y: e.clientY, pan: panMode && !swipe, swipe, moved: 0 };
            if (swipe) this.opts.onSwipeDrag && this.opts.onSwipeDrag(e.clientX);
            cv.classList.add('grabbing');
        });
        this.on(cv, 'pointermove', (e) => {
            if (pointers.has(e.pointerId)) pointers.set(e.pointerId, [e.clientX, e.clientY]);
            if (pointers.size === 2) {
                const [a, b] = [...pointers.values()];
                const d = Math.hypot(a[0] - b[0], a[1] - b[1]);
                if (pinch) this.zoomBy(pinch / d);
                pinch = d;
                return;
            }
            if (drag) {
                const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
                drag.x = e.clientX; drag.y = e.clientY;
                drag.moved += Math.abs(dx) + Math.abs(dy);
                if (drag.swipe) {
                    this.opts.onSwipeDrag && this.opts.onSwipeDrag(e.clientX);
                } else if (drag.pan) {
                    const r = cv.getBoundingClientRect();
                    const s = (this.cur.dist * Math.tan(FOV / 2) * 2) / r.height;
                    const cy = Math.cos(this.cur.yaw), sy = Math.sin(this.cur.yaw);
                    this.goal.tx = clamp(this.goal.tx - (dx * cy + dy * sy) * s, -this.half[0], this.half[0]);
                    this.goal.tz = clamp(this.goal.tz - (-dx * sy + dy * cy) * s, -this.half[1], this.half[1]);
                } else {
                    this.goal.yaw -= dx * 0.0058;
                    this.goal.pitch = clamp(this.goal.pitch + dy * 0.0044, 0.3, Math.PI / 2 - 0.02);
                }
                this.opts.onHover && this.opts.onHover(null);
                this.kick();
            } else if (e.pointerType === 'mouse') {
                this.hoverEv = e;
                if (!this.hoverPending) {
                    this.hoverPending = true;
                    requestAnimationFrame(() => {
                        this.hoverPending = false;
                        if (this.dead || !this.hoverEv) return;
                        const uv = this.pick(this.hoverEv.clientX, this.hoverEv.clientY);
                        this.opts.onHover && this.opts.onHover(uv, this.hoverEv);
                    });
                }
            }
        });
        const end = (e) => {
            pointers.delete(e.pointerId);
            if (pointers.size < 2) pinch = 0;
            if (pointers.size === 0) { drag = null; cv.classList.remove('grabbing'); }
        };
        this.on(cv, 'pointerup', end);
        this.on(cv, 'pointercancel', end);
        this.on(cv, 'pointerleave', () => { this.hoverEv = null; this.opts.onHover && this.opts.onHover(null); });
        this.on(cv, 'contextmenu', (e) => e.preventDefault());
        // Ctrl + wheel zooms. Plain wheel keeps scrolling the page.
        this.on(cv, 'wheel', (e) => {
            if (!e.ctrlKey && !e.metaKey) return;
            e.preventDefault();
            this.setAutoOrbit(false);
            this.zoomBy(Math.exp(e.deltaY * 0.0014));
        }, { passive: false });
        this.on(cv, 'keydown', (e) => {
            const k = e.key;
            let used = true;
            if (k === 'ArrowLeft') { if (this.mode === 'relief') this.goal.yaw += 0.12; else this.goal.tx -= 0.08; }
            else if (k === 'ArrowRight') { if (this.mode === 'relief') this.goal.yaw -= 0.12; else this.goal.tx += 0.08; }
            else if (k === 'ArrowUp') { if (this.mode === 'relief') this.goal.pitch = clamp(this.goal.pitch + 0.08, 0.3, Math.PI / 2 - 0.02); else this.goal.tz -= 0.08; }
            else if (k === 'ArrowDown') { if (this.mode === 'relief') this.goal.pitch = clamp(this.goal.pitch - 0.08, 0.3, Math.PI / 2 - 0.02); else this.goal.tz += 0.08; }
            else if (k === '+' || k === '=') this.zoomBy(0.86);
            else if (k === '-' || k === '_') this.zoomBy(1.16);
            else if (k === 'r' || k === 'R') this.opts.onReset && this.opts.onReset();
            else used = false;
            if (used) { e.preventDefault(); this.setAutoOrbit(false); this.kick(); }
        });
    }

    zoomBy(f) {
        const base = this.mode === 'relief' ? this.fitTilt : this.fitFlat;
        this.userZoomed = true;
        this.goal.dist = clamp(this.goal.dist * f, base * 0.14, base * 1.8);
        this.kick();
    }

    // Saves the current view, composited on the app's background colour.
    snapshot(name) {
        this.draw();
        const out = document.createElement('canvas');
        out.width = this.canvas.width; out.height = this.canvas.height;
        const c = out.getContext('2d');
        c.fillStyle = '#f3f4f6';
        c.fillRect(0, 0, out.width, out.height);
        c.drawImage(this.canvas, 0, 0);
        out.toBlob((blob) => {
            const a = document.createElement('a');
            a.href = URL.createObjectURL(blob);
            a.download = name;
            document.body.appendChild(a);
            a.click();
            a.remove();
            setTimeout(() => URL.revokeObjectURL(a.href), 2000);
        }, 'image/png');
    }
}

// ---------------------------------------------------------------------------
// Small DOM + SVG helpers
// ---------------------------------------------------------------------------
function el(html) {
    const t = document.createElement('template');
    t.innerHTML = html.trim();
    return t.content.firstElementChild;
}
function sparkline(values, color) {
    const w = 84, h = 32;
    if (!values || !values.length) return '';
    const max = Math.max(...values, 1e-6), min = Math.min(...values);
    const span = Math.max(max - min, 1e-6);
    const pts = values.map((v, i) => [(i / (values.length - 1)) * (w - 5) + 1, h - 3 - ((v - min) / span) * (h - 8)]);
    const d = pts.map((p, i) => `${i ? 'L' : 'M'}${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join('');
    const last = pts[pts.length - 1];
    return `<svg class="spark" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" aria-hidden="true"><path d="${d}" fill="none" stroke="${color}" stroke-width="1.700" stroke-linejoin="round" stroke-linecap="round"/><circle cx="${last[0]}" cy="${last[1]}" r="2.500" fill="${color}"/></svg>`;
}
function ring(value, color, label) {
    const r = 28, c = 2 * Math.PI * r;
    const v = clamp(value, 0, 100);
    return `<div class="ring-w"><div class="ring-v"><svg viewBox="0 0 66 66" role="img" aria-label="${esc(label)}: ${v.toFixed(0)} percent">
        <circle cx="33" cy="33" r="${r}" fill="none" stroke="rgba(17, 24, 39, 0.085)" stroke-width="4"/>
        <circle cx="33" cy="33" r="${r}" fill="none" stroke="${color}" stroke-width="4" stroke-linecap="round" stroke-dasharray="${c}" stroke-dashoffset="${c * (1 - v / 100)}"/>
        </svg><b>${v.toFixed(0)}%</b></div>${esc(label)}</div>`;
}

// ---------------------------------------------------------------------------
// Stage: canvas, dock, callouts, pointer readout
// ---------------------------------------------------------------------------
function makeStage(root, stageEl, cfg, api) {
    const view = stageEl.querySelector('.view');
    const labels = stageEl.querySelector('.labels');
    const tip = stageEl.querySelector('.tip');
    const dock = stageEl.querySelector('.dock');
    const divider = stageEl.querySelector('.divider');
    const tagL = stageEl.querySelector('.side-tag.left');
    const tagR = stageEl.querySelector('.side-tag.right');
    const loading = stageEl.querySelector('.loading');
    const state = { mode: null, selected: null, cfg };

    const scene = new Scene(view, {
        ariaLabel: cfg.aria,
        grade: 0,
        freeWidth: () => {
            const mid = stageEl.querySelector('.hud-center');
            return mid && getComputedStyle(mid).display !== 'none' ? mid.getBoundingClientRect().width : view.getBoundingClientRect().width;
        },
        onReady: () => { loading.classList.add('done'); setTimeout(() => loading.remove(), 500); },
        onDraw: () => placeOverlays(),
        onHover: (uv, ev) => showTip(uv, ev),
        onSwipeDrag: (x) => setSwipeFromClient(x),
        onReset: () => setMode(state.mode, true),
        onOrbit: (on) => { const b = dock.querySelector('[data-act=orbit]'); if (b) b.setAttribute('aria-pressed', on); },
    });
    state.scene = scene;

    if (!scene.ok) {
        loading.classList.add('done');
        view.innerHTML = `<img class="fallback" alt="${esc(cfg.aria)}" src="${cfg.fallback}"><div class="fallback-note">This browser has WebGL2 turned off, so the interactive view is replaced by a static image.</div>`;
        dock.style.display = 'none';
        state.dispose = () => {};
        return state;
    }

    function placeOverlays() {
        if (state.hot) {
            const r = view.getBoundingClientRect();
            const placed = [];
            state.hot.forEach((h, i) => {
                const p = scene.project(h.u, h.v);
                if (!p) return;
                const on = p.ok && p.x > -10 && p.x < r.width + 10 && p.y > -10 && p.y < r.height + 10;
                h.node.style.display = on ? 'block' : 'none';
                h.node.style.transform = `translate(${p.x.toFixed(1)}px, ${p.y.toFixed(1)}px)`;
                const wanted = i === state.selected;
                const clear = !placed.some((q) => Math.abs(q.x - p.x) < 170 && Math.abs(q.y - p.y) < 50);
                const show = on && wanted && clear;
                h.node.classList.toggle('pinned', show);
                if (show) placed.push(p);
            });
        }
        if (scene.u.swipe >= 0 && scene.u.swipe <= 1 && state.showDivider) {
            const a = scene.project(scene.u.swipe, 0), b = scene.project(scene.u.swipe, 1);
            if (a && b) {
                divider.style.transform = `translate(${a.x.toFixed(1)}px, ${a.y.toFixed(1)}px)`;
                divider.style.height = `${(b.y - a.y).toFixed(1)}px`;
            }
            const bl = scene.project(0, 1), br = scene.project(1, 1);
            if (bl && br) {
                tagL.style.transform = `translate(${(bl.x + 10).toFixed(1)}px, ${(bl.y - tagL.offsetHeight - 10).toFixed(1)}px)`;
                tagR.style.transform = `translate(${(br.x - tagR.offsetWidth - 10).toFixed(1)}px, ${(br.y - tagR.offsetHeight - 10).toFixed(1)}px)`;
            }
        }
    }

    function setSwipeFromClient(clientX) {
        const r = view.getBoundingClientRect();
        const px = clientX - r.left;
        const a = scene.project(0, 0.5), b = scene.project(1, 0.5);
        if (!a || !b) return;
        setSwipe((px - a.x) / (b.x - a.x));
    }
    function setSwipe(v) {
        scene.u.swipe = clamp(v, 0, 1);
        const grip = divider.querySelector('.grip');
        grip.setAttribute('aria-valuenow', Math.round(scene.u.swipe * 100));
        scene.kick();
    }

    function setMode(mode, resetCamera) {
        const changed = state.mode !== mode;
        state.mode = mode;
        dock.querySelectorAll('[data-mode]').forEach((b) => b.setAttribute('aria-pressed', b.dataset.mode === mode));
        const m = (cfg.modes.find((x) => x.id === mode)) || cfg.modes[0];
        if (m.swipe === 'drag') { if (scene.u.swipe < 0 || scene.u.swipe === 0 || scene.u.swipe === 1) scene.u.swipe = 0.5; }
        else scene.u.swipe = m.swipe;
        state.showDivider = m.swipe === 'drag';
        divider.classList.toggle('show', state.showDivider);
        tagL.classList.toggle('show', state.showDivider);
        tagR.classList.toggle('show', state.showDivider);
        scene.canvas.classList.toggle('swiping', state.showDivider);
        if (changed || resetCamera) {
            scene.userZoomed = false;
            scene.pose(m.pose || 'flat');
            scene.setAutoOrbit(m.pose === 'relief' && cfg.kind === 'risk' && !!state.orbitPref);
        }
        scene.kick();
    }
    state.setMode = setMode;
    state.setOrbitPref = (v) => { state.orbitPref = v; };

    function showTip(uv, ev) {
        if (!uv || !ev || !scene.data) { tip.classList.remove('show'); return; }
        tip.innerHTML = cfg.readout(uv, scene);
        const r = view.getBoundingClientRect();
        const w = tip.offsetWidth, h = tip.offsetHeight;
        let x = ev.clientX - r.left + 15, y = ev.clientY - r.top + 15;
        if (x + w > r.width - 6) x -= w + 28;
        if (y + h > r.height - 6) y -= h + 28;
        tip.style.transform = `translate(${x}px, ${y}px)`;
        tip.classList.add('show');
    }

    function setThreshold(v, fromInput) {
        scene.u.th = v;
        const input = dock.querySelector('input[data-th]');
        if (input) {
            if (!fromInput) input.value = v;
            input.style.setProperty('--fill', `${((v - input.min) / (input.max - input.min)) * 100}%`);
        }
        const out = dock.querySelector('output[data-th]');
        if (out && cfg.shareAbove) out.innerHTML = `Score ≥ <b>${v.toFixed(2)}</b> · <b>${cfg.shareAbove(v).toFixed(1)}%</b> of land`;
        api.onThreshold && api.onThreshold(v);
        scene.kick();
    }
    state.setThreshold = setThreshold;

    // Dock wiring
    dock.addEventListener('click', (e) => {
        const b = e.target.closest('button');
        if (!b) return;
        if (b.dataset.mode) setMode(b.dataset.mode);
        if (b.dataset.overlay) {
            scene.u.overlayMode = +b.dataset.overlay;
            dock.querySelectorAll('[data-overlay]').forEach((o) => o.setAttribute('aria-pressed', o === b));
            scene.kick();
        }
        if (b.dataset.layer) {
            const on = b.getAttribute('aria-pressed') !== 'true';
            b.setAttribute('aria-pressed', on);
            scene.u[b.dataset.layer] = on ? 1 : 0;
            scene.kick();
        }
        const act = b.dataset.act;
        if (act === 'zoom-in') { scene.zoomBy(0.8); scene.setAutoOrbit(false); }
        if (act === 'zoom-out') { scene.zoomBy(1.25); scene.setAutoOrbit(false); }
        if (act === 'reset') { api.clearSelection && api.clearSelection(); setMode(state.mode, true); }
        if (act === 'orbit') scene.setAutoOrbit(!scene.autoOrbit);
        if (act === 'tone') {
            scene.u.grade = scene.u.grade > 0.5 ? 0 : 1;
            b.setAttribute('aria-pressed', scene.u.grade > 0.5);
            b.title = scene.u.grade > 0.5 ? 'Show natural colour' : 'Show graphite tone';
            scene.kick();
        }
        if (act === 'snapshot') scene.snapshot(`floodvision_${cfg.kind}_view.png`);
    });
    dock.addEventListener('input', (e) => {
        const t = e.target;
        if (t.dataset.th !== undefined) setThreshold(parseFloat(t.value), true);
        if (t.dataset.opacity !== undefined) {
            scene.u.overlay = parseFloat(t.value);
            t.style.setProperty('--fill', `${scene.u.overlay * 100}%`);
            const o = dock.querySelector('output[data-opacity]');
            if (o) o.innerHTML = `Overlay <b>${Math.round(scene.u.overlay * 100)}%</b>`;
            scene.kick();
        }
    });

    // Swipe grip: keyboard and pointer
    const grip = divider.querySelector('.grip');
    grip.addEventListener('pointerdown', (e) => {
        grip.setPointerCapture(e.pointerId);
        const mv = (m) => setSwipeFromClient(m.clientX);
        const up = () => { grip.removeEventListener('pointermove', mv); grip.removeEventListener('pointerup', up); };
        grip.addEventListener('pointermove', mv);
        grip.addEventListener('pointerup', up);
        e.stopPropagation();
    });
    grip.addEventListener('keydown', (e) => {
        if (e.key === 'ArrowLeft') { setSwipe(scene.u.swipe - 0.02); e.preventDefault(); }
        if (e.key === 'ArrowRight') { setSwipe(scene.u.swipe + 0.02); e.preventDefault(); }
    });

    state.setHotspots = (list) => {
        labels.innerHTML = '';
        state.hot = list.map((h, i) => {
            const node = el(`<div class="callout" style="display:none"><div class="ring"></div><button class="mark" aria-label="Zone ${i + 1}: ${esc(h.where)}"></button>
                <div class="card"><b>Zone ${String(i + 1).padStart(2, '0')} · ${esc(h.where)}</b><span>Score ${h.score.toFixed(2)} · ${h.area.toFixed(2)}% of land</span></div></div>`);
            node.querySelector('.mark').addEventListener('click', () => api.selectHotspot && api.selectHotspot(i));
            labels.appendChild(node);
            return { ...h, node };
        });
        scene.kick();
    };
    state.selectHot = (i) => {
        state.selected = i;
        (state.hot || []).forEach((h, k) => {
            h.node.classList.toggle('on', k === i);
        });
        if (i != null && state.hot && state.hot[i]) scene.focusOn(state.hot[i].u, state.hot[i].v);
        scene.kick();
    };

    tagL.textContent = cfg.labelA || '';
    tagR.textContent = cfg.labelB || '';
    state.applyCfg = (c) => { state.cfg = c; cfg = c; tagL.textContent = c.labelA || ''; tagR.textContent = c.labelB || ''; };
    state.dispose = () => scene.dispose();
    return state;
}

function stageShell() {
    return `
        <div class="view"></div>
        <div class="labels"></div>
        <i class="tick tl"></i><i class="tick tr"></i><i class="tick bl"></i><i class="tick br"></i>
        <div class="divider"><div class="grip" role="slider" tabindex="0" aria-label="Comparison position" aria-valuemin="0" aria-valuemax="100" aria-valuenow="50">${ICONS.swipe}</div></div>
        <div class="side-tag left"></div><div class="side-tag right"></div>
        <div class="tip"></div>
        <div class="loading">LOADING SCENE</div>
        <div class="dock"></div>`;
}

const iconButtons = (kind) => `<span class="icons">
    <button class="iconbtn" data-act="zoom-in" title="Zoom in (+)" aria-label="Zoom in">${ICONS.plus}</button>
    <button class="iconbtn" data-act="zoom-out" title="Zoom out (-)" aria-label="Zoom out">${ICONS.minus}</button>
    <button class="iconbtn" data-act="reset" title="Reset view (R)" aria-label="Reset view">${ICONS.reset}</button>
    ${kind === 'risk' ? `<button class="iconbtn" data-act="orbit" title="Slow orbit" aria-label="Toggle slow orbit" aria-pressed="false">${ICONS.orbit}</button>` : ''}
    <button class="iconbtn" data-act="tone" title="Show graphite tone" aria-label="Toggle graphite tone" aria-pressed="false">${ICONS.tone}</button>
    <button class="iconbtn" data-act="snapshot" title="Save this view as PNG" aria-label="Save this view as PNG">${ICONS.camera}</button>
</span>`;

// ---------------------------------------------------------------------------
// Per-workflow config
// ---------------------------------------------------------------------------
function riskConfig(d) {
    const total = d.hist256.reduce((a, b) => a + b, 0) || 1;
    return {
        kind: 'risk', kindId: 0, relief: true,
        a: d.a, d: d.d, e: d.e, fallback: d.overlay_fallback || d.a,
        aria: `Risk surface for ${d.scene_name}. Drag to rotate, plus and minus to zoom, R to reset.`,
        labelA: 'Satellite capture', labelB: 'Flood risk',
        shareAbove: (v) => {
            const start = Math.round(clamp(v, 0, 1) * 255);
            let n = 0;
            for (let i = start; i < d.hist256.length; i++) n += d.hist256[i];
            return (n / total) * 100;
        },
        modes: [
            { id: 'relief', label: '3D relief', pose: 'relief', swipe: -1 },
            { id: 'flat', label: 'Flat map', pose: 'flat', swipe: -1 },
            { id: 'swipe', label: 'Swipe', pose: 'flat', swipe: 'drag' },
        ],
        readout: (uv, scene) => {
            const score = scene.sample(uv[0], uv[1], 0) / 255;
            const cls = Math.round(scene.sample(uv[0], uv[1], 2) / 60);
            const info = CLASS_INFO[clamp(cls, 0, 4)];
            const x = Math.round(uv[0] * d.width), y = Math.round(uv[1] * d.height);
            return `<div class="row"><i class="sw" style="background:${info.color}"></i>${info.name}</div>
                ${cls === 0 || cls === 4 ? '' : `<b>${score.toFixed(2)}</b> <span style="color:var(--muted)">score</span>`}
                <div class="xy">x ${x} · y ${y}</div>`;
        },
    };
}
function dockRisk(dock, c, d) {
    dock.innerHTML = `
        <span class="seg" role="group" aria-label="View">${c.modes.map((m) => `<button data-mode="${m.id}" aria-pressed="false">${m.label}</button>`).join('')}</span>
        <span class="seg" role="group" aria-label="Overlay">
            <button data-overlay="1" aria-pressed="true" title="Red shows land at or above the chosen score">Heat</button>
            <button data-overlay="2" aria-pressed="false" title="The model's four classes">Classes</button>
            <button data-overlay="0" aria-pressed="false" title="Only the image">Off</button>
        </span>
        <label class="range"><input type="range" data-th min="${d.slider_min}" max="1" step="0.005" value="${d.default_th}" aria-label="Score threshold"><output data-th></output></label>
        ${iconButtons('risk')}`;
}
function viewerConfig(d) {
    const isCloud = d.kind === 'cloud';
    return {
        kind: d.kind, kindId: isCloud ? 1 : 2, relief: false,
        a: d.a, b: d.b, d: d.d, fallback: d.b,
        aria: `${d.label_a} compared with ${d.label_b}. Drag the divider to compare, plus and minus to zoom, R to reset.`,
        labelA: d.label_a, labelB: d.label_b,
        modes: [
            { id: 'swipe', label: 'Swipe', pose: 'flat', swipe: 'drag' },
            { id: 'a', label: d.short_a, pose: 'flat', swipe: 1 },
            { id: 'b', label: d.short_b, pose: 'flat', swipe: 0 },
        ],
        readout: (uv, scene) => {
            const r = scene.sample(uv[0], uv[1], 0) > 127, g = scene.sample(uv[0], uv[1], 1) > 127;
            let name, color;
            if (isCloud) {
                name = r ? 'Cloud' : (g ? 'Cloud shadow' : 'Clear surface');
                color = r ? '#8adbff' : (g ? '#806bff' : '#6b7280');
            } else {
                name = g ? 'Excluded: cloud' : (r ? 'Changed' : 'No change');
                color = g ? '#9ea1a8' : (r ? '#d91f36' : '#6b7280');
            }
            return `<div class="row"><i class="sw" style="background:${color}"></i>${name}</div><div class="xy">x ${Math.round(uv[0] * d.width)} · y ${Math.round(uv[1] * d.height)}</div>`;
        },
    };
}
function dockViewer(dock, c, d) {
    dock.innerHTML = `
        <span class="seg" role="group" aria-label="View">${c.modes.map((m) => `<button data-mode="${m.id}" aria-pressed="false">${esc(m.label)}</button>`).join('')}</span>
        <button class="chip" data-layer="l1" aria-pressed="true" style="--sw:${d.kind === 'cloud' ? '#8adbff' : '#d91f36'}"><i></i>${esc(d.layer1)}</button>
        <button class="chip" data-layer="l2" aria-pressed="true" style="--sw:${d.kind === 'cloud' ? '#806bff' : '#9ea1a8'}"><i></i>${esc(d.layer2)}</button>
        <label class="range"><input type="range" data-opacity min="0" max="1" step="0.01" value="1" style="--fill:100%" aria-label="Overlay strength"><output data-opacity style="min-width:0">Overlay <b>100%</b></output></label>
        ${iconButtons(d.kind)}`;
}

// ---------------------------------------------------------------------------
// Dashboard
// ---------------------------------------------------------------------------
function buildDashboard(host, d, actions) {
    const stats = d.stats;
    const tiles = [
        { cls: 1, label: 'Higher risk', v: stats.high, spark: d.spark.high, color: '#d91f36' },
        { cls: 2, label: 'Moderate risk', v: stats.moderate, spark: d.spark.moderate, color: '#c28a00' },
        { cls: 3, label: 'Lower risk', v: stats.low, spark: d.spark.low, color: '#0f9d8a' },
        { cls: 0, label: 'Visible water', v: stats.water, spark: d.spark.water, color: '#3f7de8' },
    ];
    const wfIcon = { risk: ICONS.water, cloud: ICONS.cloud, change: ICONS.layers };

    host.innerHTML = `
    <div class="dash">
      <section class="stage" aria-label="Flood risk scene">
        ${stageShell()}
        <div class="col left">
          <div class="intro">
            <h1 class="title">Flood Analytics <span class="live">${esc(d.source_chip)}</span></h1>
            <p>${esc(d.scene_name)}${d.date ? ` · <span class="nb">${esc(d.date)}</span>` : ''}</p>
          </div>
          <div class="panel">
            <div class="p-head"><span class="p-title">Overview</span></div>
            ${tiles.map((t) => `<button class="tile" data-cls="${t.cls}" aria-pressed="false" title="Show only ${esc(t.label.toLowerCase())} on the map">
                <span class="glyph" style="--sw:${t.color}"><i></i></span>
                <span><span class="tile-l">${t.label}</span><span class="tile-v">${t.v.toFixed(1)}%</span></span>
                ${sparkline(t.spark, t.color)}
            </button>`).join('')}
          </div>
        </div>
        <div class="hud-center"><div class="readout" data-readout></div></div>
        <div class="col right">
          <div class="panel">
            <div class="p-head"><span class="p-title">Risk insights</span></div>
            <div class="ptabs" role="tablist">
              <button role="tab" aria-selected="true" data-tab="dist">Score</button>
              <button role="tab" aria-selected="false" data-tab="ctx">Context</button>
            </div>
            <div data-pane="dist">
              <div class="hist" data-hist title="Select a score to set the map threshold"></div>
              <div class="hero-num">${d.score_mean.toFixed(2)}</div>
              <div class="hero-sub">Mean score</div>
              <div class="split"><div><b>${d.score_min.toFixed(2)}</b><span>Lowest</span></div><div><b>${d.score_max.toFixed(2)}</b><span>Highest</span></div></div>
            </div>
            <div data-pane="ctx" hidden>${d.context.map(([k, v]) => `<div class="kv-row"><span>${esc(k)}</span><b>${esc(v)}</b></div>`).join('')}</div>
          </div>
          <div class="panel">
            <div class="p-head"><span class="p-title">Scene coverage</span></div>
            <div class="rings">
              ${ring(100 - stats.nodata, '#161a22', 'Analysed')}
              ${ring(100 - stats.water - stats.nodata, '#6b7280', 'Land')}
              ${ring(stats.water, '#3f7de8', 'Water')}
            </div>
          </div>
          <div class="panel">
            <div class="p-head"><span class="p-title">Hotspots</span></div>
            <div data-hot>${d.hotspots.length ? d.hotspots.map((h, i) => `<button class="list-btn" data-hot-i="${i}" aria-pressed="false" title="Fly to this zone">
                <span class="lb-ico">${String(i + 1).padStart(2, '0')}</span>
                <span><span class="lb-t">${esc(h.where)}</span><span class="lb-s">Score ${h.score.toFixed(2)}</span></span>
                <span class="bars" aria-label="Relative size ${Math.ceil(h.rank * 4)} of 4">${[0, 1, 2, 3].map((b) => `<i class="${h.rank * 4 > b ? 'on' : ''}" style="height:${5 + b * 3.6}px"></i>`).join('')}</span>
            </button>`).join('') : '<div class="note-mini">No hotspots in this image.</div>'}</div>
          </div>
        </div>
      </section>

      <section class="lower">
        <div class="panel">
          <div class="p-head"><span class="p-title">Risk profile</span>
            <span class="seg" role="group" aria-label="Direction"><button data-axis="we" aria-pressed="true">West – East</button><button data-axis="ns" aria-pressed="false">North – South</button></span>
          </div>
          <div class="profile">
            <div class="prof-stats" data-prof-stats></div>
            <div class="chart" data-chart aria-label="Mean land score along the scene"><div class="c-tip"></div></div>
          </div>
        </div>
        <div class="panel">
          <div class="p-head"><span class="p-title">Workflows</span></div>
          ${d.workflows.map((w) => `<button class="wf-row" data-nav="${esc(w.page)}" data-tab-target="${esc(w.tab || '')}">
              <span class="wf-ico">${wfIcon[w.id]}</span>
              <span><span class="lb-t">${esc(w.title)}</span><span class="lb-s">${esc(w.detail)}</span></span>
              <span class="state ${w.ready ? 'ok' : ''}">${w.ready ? 'Ready' : 'Not run'}</span>
              <span class="arr">${ICONS.arrow}</span>
          </button>`).join('')}
        </div>
      </section>

      <footer class="foot">
        <div class="foot-l"><span>Relative susceptibility, not a forecast.</span></div>
        <div class="foot-r">
          <button class="btn" data-act="foot-snap">${ICONS.camera}Save view</button>
          <button class="btn primary" data-nav="Results &amp; Export">${ICONS.export}Export data</button>
        </div>
      </footer>
    </div>`;

    const stageEl = host.querySelector('.stage');
    const cfg = riskConfig(d);
    dockRisk(stageEl.querySelector('.dock'), cfg, d);
    const api = {
        selectHotspot: (i) => selectHot(i),
        clearSelection: () => selectHot(null),
        onThreshold: (v) => drawHist(v),
    };
    const stage = makeStage(host, stageEl, cfg, api);
    const { scene } = stage;

    const readout = host.querySelector('[data-readout]');
    readout.textContent = 'Height = risk score, not elevation';

    // ---- Hotspots
    function selectHot(i) {
        const next = stage.selected === i ? null : i;
        host.querySelectorAll('[data-hot-i]').forEach((b) => b.setAttribute('aria-pressed', +b.dataset.hotI === next));
        stage.selectHot(next);
        if (next == null && scene.ok) stage.setMode(stage.mode, true);
    }
    host.querySelectorAll('[data-hot-i]').forEach((b) => b.addEventListener('click', () => selectHot(+b.dataset.hotI)));

    // ---- Class focus
    host.querySelectorAll('.tile').forEach((b) => b.addEventListener('click', () => {
        const cls = +b.dataset.cls;
        const on = scene.u.focus !== cls;
        scene.u.focus = on ? cls : -1;
        host.querySelectorAll('.tile').forEach((t) => t.setAttribute('aria-pressed', on && +t.dataset.cls === cls));
        if (on && scene.u.overlayMode === 0) {
            scene.u.overlayMode = 2;
            host.querySelectorAll('[data-overlay]').forEach((o) => o.setAttribute('aria-pressed', o.dataset.overlay === '2'));
        }
        scene.kick();
    }));

    // ---- Tabs
    const tabs = host.querySelectorAll('.ptabs [data-tab]');
    tabs.forEach((t) => t.addEventListener('click', () => {
        tabs.forEach((o) => o.setAttribute('aria-selected', o === t));
        host.querySelectorAll('[data-pane]').forEach((p) => { p.hidden = p.dataset.pane !== t.dataset.tab; });
        if (t.dataset.tab === 'dist') drawHist(scene.u.th);
    }));

    // ---- Histogram (a 0-1 scale over 40 bins; the marker follows the threshold)
    const histEl = host.querySelector('[data-hist]');
    function drawHist(th) {
        const w = histEl.clientWidth || 260, h = 86, base = h - 14;
        const bins = d.hist40;
        const lo = Math.max(0, d.slider_min - 0.02);
        const first = Math.floor(lo * bins.length);
        const shown = bins.slice(first);
        const max = Math.max(...shown, 1e-6);
        const bw = w / shown.length;
        const barW = Math.max(1, bw - 2);
        const x = (v) => ((v - lo) / (1 - lo)) * w;
        const bars = shown.map((n, i) => {
            const bh = Math.max(n > 0 ? 2 : 0, (n / max) * (base - 6));
            const start = lo + (i / shown.length) * (1 - lo);
            const on = start + 1e-6 >= th - (1 - lo) / shown.length / 2;
            const px = i * bw + 1, top = base - bh;
            const r = Math.min(2, barW / 2, bh);
            return `<path d="M${px} ${base}V${top + r}Q${px} ${top} ${px + r} ${top}H${px + barW - r}Q${px + barW} ${top} ${px + barW} ${top + r}V${base}Z" fill="${on ? '#d91f36' : 'rgba(17, 24, 39, 0.221)'}"><title>Score ${start.toFixed(2)}: ${(n * 100).toFixed(1)}% of land</title></path>`;
        }).join('');
        const tx = x(th);
        const mod = x(0.58);
        histEl.innerHTML = `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Distribution of land scores. The threshold is at ${th.toFixed(2)}.">
            <line x1="0" x2="${w}" y1="${base + .5}" y2="${base + .5}" stroke="rgba(17, 24, 39, 0.119)"/>
            ${bars}
            ${d.score_max >= 0.58 && lo < 0.58 ? `<line x1="${mod}" x2="${mod}" y1="3" y2="${base}" stroke="rgba(17, 24, 39, 0.289)"/>` : ''}
            <line x1="${tx}" x2="${tx}" y1="0" y2="${base}" stroke="#161a22" stroke-width="1.500"/>
            <circle cx="${tx}" cy="4" r="3.500" fill="#fff" stroke="#16171a" stroke-width="1.500"/>
            ${mod > 92 || lo >= 0.58 ? `<text x="0" y="${h - 1}" font-size="9.500" fill="#6b7280">${lo.toFixed(2)}</text>` : ''}
            ${d.score_max >= 0.58 && lo < 0.58 ? `<text x="${mod}" y="${h - 1}" font-size="9.500" fill="#4f5663" text-anchor="middle">0.58 high</text>` : ''}
            <text x="${w}" y="${h - 1}" font-size="9.500" fill="#6b7280" text-anchor="end">1.00</text>
        </svg>`;
    }
    histEl.addEventListener('click', (e) => {
        const r = histEl.getBoundingClientRect();
        const lo = Math.max(0, d.slider_min - 0.02);
        const v = lo + ((e.clientX - r.left) / r.width) * (1 - lo);
        stage.setThreshold(clamp(Math.round(v * 200) / 200, d.slider_min, 1));
    });

    // ---- Profile chart
    const chart = host.querySelector('[data-chart]');
    const cTip = chart.querySelector('.c-tip');
    const profStats = host.querySelector('[data-prof-stats]');
    let axis = 'we';
    function drawProfile() {
        const series = d.profile[axis];
        const w = chart.clientWidth || 500, h = chart.clientHeight || 170;
        const L = 30, R = 8, T = 14, B = 20;
        const iw = w - L - R, ih = h - T - B;
        const vals = series.map((v) => (v == null ? null : v));
        const finite = vals.filter((v) => v != null);
        if (!finite.length) return;
        const lo = Math.max(0, Math.floor(Math.min(...finite) * 5 - 0.5) / 5);
        const hi = Math.min(1, Math.ceil(Math.max(...finite) * 5 + 0.2) / 5);
        const X = (i) => L + (i / (vals.length - 1)) * iw;
        const Y = (v) => T + (1 - (v - lo) / Math.max(hi - lo, 1e-6)) * ih;
        let line = '', pen = false;
        vals.forEach((v, i) => {
            if (v == null) { pen = false; return; }
            line += `${pen ? 'L' : 'M'}${X(i).toFixed(1)} ${Y(v).toFixed(1)}`;
            pen = true;
        });
        const firstI = vals.findIndex((v) => v != null);
        const lastI = vals.length - 1 - [...vals].reverse().findIndex((v) => v != null);
        const area = `${line}L${X(lastI).toFixed(1)} ${T + ih}L${X(firstI).toFixed(1)} ${T + ih}Z`;
        const maxV = Math.max(...finite), minV = Math.min(...finite);
        const peakI = vals.indexOf(maxV);
        const ticks = [];
        for (let t = lo; t <= hi + 1e-6; t += (hi - lo) / 3) ticks.push(t);
        const ends = axis === 'we' ? ['West', 'Centre', 'East'] : ['North', 'Centre', 'South'];
        const svg = `<svg viewBox="0 0 ${w} ${h}" aria-hidden="true">
            <defs><linearGradient id="pf" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#d91f36" stop-opacity=".3"/><stop offset="1" stop-color="#d91f36" stop-opacity="0"/></linearGradient></defs>
            ${ticks.map((t) => `<line x1="${L}" x2="${w - R}" y1="${Y(t).toFixed(1)}" y2="${Y(t).toFixed(1)}" stroke="rgba(17, 24, 39, 0.064)"/><text x="${L - 7}" y="${(Y(t) + 3).toFixed(1)}" text-anchor="end">${t.toFixed(2)}</text>`).join('')}
            <path d="${area}" fill="url(#pf)"/>
            <path d="${line}" fill="none" stroke="#d91f36" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>
            <text x="${L}" y="${h - 4}">${ends[0]}</text><text x="${L + iw / 2}" y="${h - 4}" text-anchor="middle">${ends[1]}</text><text x="${w - R}" y="${h - 4}" text-anchor="end">${ends[2]}</text>
            <g data-peak><circle cx="${X(peakI).toFixed(1)}" cy="${Y(maxV).toFixed(1)}" r="4.500" fill="#fff" stroke="#16171a" stroke-width="2"/>
            <text x="${clamp(X(peakI), L + 26, w - R - 26).toFixed(1)}" y="${Math.max(10, Y(maxV) - 8).toFixed(1)}" text-anchor="middle" style="fill:#161a22;font-weight:600">${maxV.toFixed(2)}</text></g>
            <g data-cross style="display:none"><line y1="${T}" y2="${T + ih}" stroke="rgba(17, 24, 39, 0.468)"/><circle r="4.500" fill="#fff" stroke="#16171a" stroke-width="2"/></g>
            <rect x="${L}" y="0" width="${iw}" height="${h}" fill="transparent" data-hit/>
        </svg>`;
        chart.querySelectorAll('svg').forEach((n) => n.remove());
        chart.insertAdjacentHTML('afterbegin', svg);
        profStats.innerHTML = `<div class="hero-num">${maxV.toFixed(2)}</div><div class="hero-sub">Peak score</div>
            <div class="split"><div><b>${minV.toFixed(2)}</b><span>Lowest</span></div><div><b>${(finite.reduce((a, b) => a + b, 0) / finite.length).toFixed(2)}</b><span>Average</span></div></div>`;
        const hit = chart.querySelector('[data-hit]');
        const cross = chart.querySelector('[data-cross]');
        const peak = chart.querySelector('[data-peak]');
        const label = axis === 'we' ? 'west' : 'north';
        const move = (e) => {
            const r = chart.getBoundingClientRect();
            const i = clamp(Math.round(((e.clientX - r.left - L) / iw) * (vals.length - 1)), 0, vals.length - 1);
            const v = vals[i];
            if (v == null) return;
            cross.style.display = '';
            peak.style.display = 'none';
            cross.querySelector('line').setAttribute('x1', X(i)); cross.querySelector('line').setAttribute('x2', X(i));
            const c = cross.querySelector('circle'); c.setAttribute('cx', X(i)); c.setAttribute('cy', Y(v));
            cTip.innerHTML = `${v.toFixed(2)} <span>· ${Math.round((i / (vals.length - 1)) * 100)}% from ${label}</span>`;
            cTip.classList.add('show');
            const tw = cTip.offsetWidth;
            cTip.style.transform = `translate(${clamp(X(i) - tw / 2, 0, w - tw)}px, ${Math.max(0, Y(v) - 32)}px)`;
            scene.u.scanAxis = axis === 'we' ? 0 : 1;
            scene.u.scan = i / (vals.length - 1);
            scene.kick();
        };
        const leave = () => {
            cross.style.display = 'none';
            peak.style.display = '';
            cTip.classList.remove('show');
            scene.u.scanAxis = -1;
            scene.kick();
        };
        hit.addEventListener('pointermove', move);
        hit.addEventListener('pointerleave', leave);
    }
    host.querySelectorAll('[data-axis]').forEach((b) => b.addEventListener('click', () => {
        axis = b.dataset.axis;
        host.querySelectorAll('[data-axis]').forEach((o) => o.setAttribute('aria-pressed', o === b));
        drawProfile();
    }));
    const lowerRO = new ResizeObserver(() => { drawProfile(); if (!histEl.closest('[hidden]')) drawHist(scene.ok ? scene.u.th : d.default_th); });
    lowerRO.observe(chart);
    lowerRO.observe(histEl);

    // ---- Actions routed to Python
    host.querySelectorAll('[data-nav]').forEach((b) => b.addEventListener('click', () => actions.nav(b.dataset.nav, b.dataset.tabTarget)));
    host.querySelector('[data-act=foot-snap]').addEventListener('click', () => scene.ok && scene.snapshot('floodvision_risk_view.png'));

    const prevDispose = stage.dispose;
    stage.dispose = () => { lowerRO.disconnect(); prevDispose(); };

    if (scene.ok) {
        stage.setHotspots(d.hotspots);
        scene.setData(cfg).then(() => {
            scene.pose('relief', true);
            stage.setOrbitPref(true);
            stage.setMode('relief', true);
            stage.setThreshold(d.default_th);
        });
        scene.cur.relief = 0;
        stage.mode = null;
        stage.setThreshold(d.default_th);
    }
    return stage;
}

function buildViewer(host, d) {
    host.innerHTML = `<div class="viewer" style="--viewer-h:${d.height || 720}px"><section class="stage" aria-label="${esc(d.label_a)} and ${esc(d.label_b)}">${stageShell()}</section></div>`;
    const stageEl = host.querySelector('.stage');
    const cfg = viewerConfig(d);
    dockViewer(stageEl.querySelector('.dock'), cfg, d);
    const stage = makeStage(host, stageEl, cfg, {});
    const { scene } = stage;
    if (scene.ok) {
        scene.u.markSide = d.kind === 'cloud' ? 0 : 1;
        scene.setData(cfg).then(() => stage.setMode('swipe', true));
    }
    return stage;
}

function buildRiskViewer(host, d) {
    host.innerHTML = `<div class="viewer" style="--viewer-h:${d.height || 720}px"><section class="stage" aria-label="Flood risk scene">${stageShell()}</section></div>`;
    const stageEl = host.querySelector('.stage');
    const cfg = riskConfig(d);
    dockRisk(stageEl.querySelector('.dock'), cfg, d);
    const stage = makeStage(host, stageEl, cfg, {});
    const { scene } = stage;
    if (scene.ok) {
        scene.setData(cfg).then(() => {
            stage.setOrbitPref(false);
            stage.setMode('relief', true);
            stage.setThreshold(d.default_th);
        });
        stage.setThreshold(d.default_th);
    }
    return stage;
}

// ---------------------------------------------------------------------------
// Streamlit entry point
// ---------------------------------------------------------------------------
export default function (component) {
    const { data, parentElement, setTriggerValue } = component;
    const root = parentElement.querySelector('#fv-root') || parentElement;
    if (!data) return undefined;
    if (root.__fvSig === data.sig) return undefined;
    if (root.__fvStage) root.__fvStage.dispose();
    root.__fvSig = data.sig;
    const actions = {
        nav: (page, tab) => setTriggerValue('action', { type: 'nav', page, tab: tab || null, nonce: Date.now() }),
    };
    if (data.kind === 'dashboard') root.__fvStage = buildDashboard(root, data, actions);
    else if (data.kind === 'risk') root.__fvStage = buildRiskViewer(root, data);
    else root.__fvStage = buildViewer(root, data);
    return () => {
        if (root.__fvStage) root.__fvStage.dispose();
        root.__fvStage = null;
        root.__fvSig = null;
    };
}
