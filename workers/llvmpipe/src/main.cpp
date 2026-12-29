#define GL_GLEXT_PROTOTYPES
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GL/gl.h>
#include <GL/glext.h>

#include "scene.h"
#include "arena.h"
#include "../../../protocol/rb_protocol.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct Mat4 {
    float m[16];
};

static inline Mat4 mat4_mul(const Mat4& a, const Mat4& b) {
    Mat4 r{};
    for (int c = 0; c < 4; ++c) {
        for (int row = 0; row < 4; ++row) {
            r.m[c * 4 + row] =
                a.m[0 * 4 + row] * b.m[c * 4 + 0] +
                a.m[1 * 4 + row] * b.m[c * 4 + 1] +
                a.m[2 * 4 + row] * b.m[c * 4 + 2] +
                a.m[3 * 4 + row] * b.m[c * 4 + 3];
        }
    }
    return r;
}

static inline Mat4 mat4_look_at(float ex, float ey, float ez, float tx, float ty, float tz, float ux, float uy, float uz) {
    float fx = tx - ex, fy = ty - ey, fz = tz - ez;
    float fl = std::sqrt(fx * fx + fy * fy + fz * fz);
    fx /= fl; fy /= fl; fz /= fl;
    float sx = fy * uz - fz * uy;
    float sy = fz * ux - fx * uz;
    float sz = fx * uy - fy * ux;
    float sl = std::sqrt(sx * sx + sy * sy + sz * sz);
    sx /= sl; sy /= sl; sz /= sl;
    float vx = sy * fz - sz * fy;
    float vy = sz * fx - sx * fz;
    float vz = sx * fy - sy * fx;
    Mat4 r{};
    r.m[0] = sx; r.m[4] = sy; r.m[8]  = sz; r.m[12] = -(sx * ex + sy * ey + sz * ez);
    r.m[1] = vx; r.m[5] = vy; r.m[9]  = vz; r.m[13] = -(vx * ex + vy * ey + vz * ez);
    r.m[2] = -fx; r.m[6] = -fy; r.m[10] = -fz; r.m[14] = (fx * ex + fy * ey + fz * ez);
    r.m[3] = 0.0f; r.m[7] = 0.0f; r.m[11] = 0.0f; r.m[15] = 1.0f;
    return r;
}

static inline Mat4 mat4_perspective(float fov_y, float aspect, float zn, float zf) {
    float f = 1.0f / std::tan(fov_y * 0.5f);
    Mat4 r{};
    r.m[0] = f / aspect;
    r.m[5] = f;
    r.m[10] = (zf + zn) / (zn - zf);
    r.m[11] = -1.0f;
    r.m[14] = (2.0f * zf * zn) / (zn - zf);
    return r;
}

static GLuint compile_shader(GLenum type, const char* src) {
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &src, nullptr);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[2048];
        glGetShaderInfoLog(s, sizeof(log), nullptr, log);
        std::fprintf(stderr, "Shader compile error:\n%s\n", log);
        std::exit(1);
    }
    return s;
}

static GLuint link_program(const char* vs_src, const char* fs_src) {
    GLuint vs = compile_shader(GL_VERTEX_SHADER, vs_src);
    GLuint fs = compile_shader(GL_FRAGMENT_SHADER, fs_src);
    GLuint p = glCreateProgram();
    glAttachShader(p, vs);
    glAttachShader(p, fs);
    glLinkProgram(p);
    GLint ok = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[2048];
        glGetProgramInfoLog(p, sizeof(log), nullptr, log);
        std::fprintf(stderr, "Program link error:\n%s\n", log);
        std::exit(1);
    }
    glDeleteShader(vs);
    glDeleteShader(fs);
    return p;
}

static const char* SKY_VS = R"GLSL(
#version 330 core
out vec2 v_uv;
void main() {
    vec2 p = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
    v_uv = p * 0.5 + 0.5;
    gl_Position = vec4(p, 0.9999, 1.0);
}
)GLSL";

static const char* SKY_FS = R"GLSL(
#version 330 core
in vec2 v_uv;
out vec4 out_col;
void main() {
    float t = 1.0 - v_uv.y;
    out_col = vec4(mix(0.06, 0.22, t), mix(0.09, 0.26, t), mix(0.16, 0.34, t), 1.0);
}
)GLSL";

static const char* FWD_VS = R"GLSL(
#version 330 core
layout(location=0) in vec3 a_pos;
layout(location=1) in vec3 a_norm;
layout(location=2) in vec4 a_tan;
layout(location=3) in vec2 a_uv;
uniform mat4 u_vp;
out vec3 v_wpos;
out vec3 v_norm;
out vec4 v_tan;
out vec2 v_uv;
void main() {
    v_wpos = a_pos;
    v_norm = a_norm;
    v_tan  = a_tan;
    v_uv   = a_uv;
    gl_Position = u_vp * vec4(a_pos, 1.0);
}
)GLSL";

static const char* FWD_FS = R"GLSL(
#version 330 core
in vec3 v_wpos;
in vec3 v_norm;
in vec4 v_tan;
in vec2 v_uv;

uniform vec3 u_cam_pos;
uniform vec4 u_base_color;
uniform int  u_has_albedo;
uniform int  u_has_normal;
uniform int  u_has_emiss;
uniform int  u_alpha_cut;
uniform sampler2D u_albedo;
uniform sampler2D u_normal;
uniform sampler2D u_emiss;

uniform int   u_light_count;
uniform int   u_light_type[8];
uniform vec3  u_light_pos[8];
uniform vec3  u_light_col[8];
uniform float u_light_int[8];

out vec4 out_col;

void main() {
    vec4 alb = u_base_color;
    if (u_has_albedo != 0) {
        vec4 s = texture(u_albedo, v_uv);
        alb *= s;
    }
    if (u_alpha_cut != 0 && alb.a < 0.5) discard;

    vec3 lr = alb.rgb * alb.rgb;
    vec3 N = normalize(v_norm);
    if (u_has_normal != 0) {
        vec3 ns = texture(u_normal, v_uv).rgb * 2.0 - 1.0;
        vec3 T = v_tan.xyz - dot(N, v_tan.xyz) * N;
        float tl2 = dot(T, T);
        T = tl2 > 1e-12 ? T * inversesqrt(tl2) : vec3(0.0, 1.0, 0.0);
        vec3 B = cross(N, T) * v_tan.w;
        vec3 pn = T * ns.x + B * ns.y + N * ns.z;
        float pl2 = dot(pn, pn);
        N = pl2 > 1e-12 ? pn * inversesqrt(pl2) : vec3(0.0, 1.0, 0.0);
    }

    float hemi = N.y * 0.5 + 0.5;
    vec3 out_rgb = lr * (vec3(0.10, 0.11, 0.14) + vec3(0.14, 0.15, 0.16) * hemi);

    vec3 V = u_cam_pos - v_wpos;
    float vl2 = dot(V, V);
    V = vl2 > 1e-12 ? V * inversesqrt(vl2) : vec3(0.0, 1.0, 0.0);

    for (int i = 0; i < u_light_count; ++i) {
        vec3 L;
        float atten;
        if (u_light_type[i] == 0) {
            L = u_light_pos[i];
            atten = u_light_int[i];
        } else {
            vec3 d = u_light_pos[i] - v_wpos;
            float d2 = dot(d, d) + 0.25;
            float inv = inversesqrt(d2);
            L = d * inv;
            atten = u_light_int[i] * inv * inv;
        }
        float ndl = max(0.0, dot(N, L));
        if (ndl > 0.0) {
            vec3 H = L + V;
            float hl2 = dot(H, H);
            H = hl2 > 1e-12 ? H * inversesqrt(hl2) : vec3(0.0, 1.0, 0.0);
            float ndh = max(0.0, dot(N, H));
            float sp = ndh * ndh;
            sp *= sp; sp *= sp; sp *= sp; sp *= sp;
            sp = sp * 0.22 * atten;
            out_rgb += (lr * (ndl * atten) + sp) * u_light_col[i];
        }
    }

    if (u_has_emiss != 0) {
        vec3 e = textureLod(u_emiss, v_uv, 0.0).rgb;
        out_rgb += e * e;
    }
    out_col = vec4(out_rgb, 1.0);
}
)GLSL";

static const char* FXAA_VS = R"GLSL(
#version 330 core
out vec2 v_uv;
void main() {
    vec2 p = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
    v_uv = p * 0.5 + 0.5;
    gl_Position = vec4(p, 0.0, 1.0);
}
)GLSL";

static const char* FXAA_FS = R"GLSL(
#version 330 core
in vec2 v_uv;
uniform sampler2D u_col;
uniform vec2 u_inv_size;
out vec4 out_col;

float luma(vec3 c) { return dot(c, vec3(0.299, 0.587, 0.114)); }

void main() {
    vec3 rc = texture(u_col, v_uv).rgb;
    float lc  = luma(rc);
    float lnw = luma(texture(u_col, v_uv + vec2(-1.0, -1.0) * u_inv_size).rgb);
    float lne = luma(texture(u_col, v_uv + vec2( 1.0, -1.0) * u_inv_size).rgb);
    float lsw = luma(texture(u_col, v_uv + vec2(-1.0,  1.0) * u_inv_size).rgb);
    float lse = luma(texture(u_col, v_uv + vec2( 1.0,  1.0) * u_inv_size).rgb);
    float lmin = min(lc, min(min(lnw, lne), min(lsw, lse)));
    float lmax = max(lc, max(max(lnw, lne), max(lsw, lse)));
    vec3 out_rgb = rc;
    if ((lmax - lmin) > max(0.0312, lmax * 0.125)) {
        float dirX = -((lnw + lne) - (lsw + lse));
        float dirY =  ((lnw + lsw) - (lne + lse));
        float red = max((lnw + lne + lsw + lse) * 0.03125, 1.0 / 128.0);
        float inv = 1.0 / (min(abs(dirX), abs(dirY)) + red);
        vec2 dir = clamp(vec2(dirX, dirY) * inv, vec2(-4.0), vec2(4.0)) * u_inv_size;
        vec3 c1 = texture(u_col, v_uv + dir * (1.0 / 3.0 - 0.5)).rgb;
        vec3 c2 = texture(u_col, v_uv + dir * (2.0 / 3.0 - 0.5)).rgb;
        vec3 avg = 0.5 * (c1 + c2);
        float la = luma(avg);
        if (la >= lmin && la <= lmax) out_rgb = avg;
    }
    out_col = vec4(sqrt(clamp(out_rgb, 0.0, 1.0)), 1.0);
}
)GLSL";

struct GpuMesh {
    GLuint vao = 0;
    GLuint vbo = 0;
    GLuint ebo = 0;
    GLsizei index_count = 0;
    uint32_t material_index = 0;
};

static double percentile(std::vector<double>& v, double p) {
    if (v.empty()) return 0.0;
    double idx = (p / 100.0) * static_cast<double>(v.size() - 1);
    size_t lo = static_cast<size_t>(std::floor(idx));
    size_t hi = std::min(lo + 1, v.size() - 1);
    double t = idx - static_cast<double>(lo);
    return v[lo] * (1.0 - t) + v[hi] * t;
}

int main(int argc, char** argv) {
    const char* scene_path = nullptr;
    const char* csv_path = nullptr;
    int width = 1280, height = 720, warmup = 300, frames = 1000;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--scene") == 0 && i + 1 < argc) scene_path = argv[++i];
        else if (std::strcmp(argv[i], "--csv") == 0 && i + 1 < argc) csv_path = argv[++i];
        else if (std::strcmp(argv[i], "--width") == 0 && i + 1 < argc) width = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--height") == 0 && i + 1 < argc) height = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) warmup = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--frames") == 0 && i + 1 < argc) frames = std::atoi(argv[++i]);
    }
    if (!scene_path) {
        std::fprintf(stderr, "Usage: %s --scene <path> [--warmup N] [--frames N] [--csv path]\n", argv[0]);
        return 1;
    }

    /* Headless EGL surfaceless context (Mesa llvmpipe) */
    auto eglGetPlatformDisplayEXT = reinterpret_cast<PFNEGLGETPLATFORMDISPLAYEXTPROC>(
        eglGetProcAddress("eglGetPlatformDisplayEXT"));
    EGLDisplay dpy = eglGetPlatformDisplayEXT
        ? eglGetPlatformDisplayEXT(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, nullptr)
        : eglGetDisplay(EGL_DEFAULT_DISPLAY);
    if (dpy == EGL_NO_DISPLAY || !eglInitialize(dpy, nullptr, nullptr)) {
        std::fprintf(stderr, "EGL init failed\n");
        return 1;
    }
    if (!eglBindAPI(EGL_OPENGL_API)) {
        std::fprintf(stderr, "eglBindAPI failed\n");
        return 1;
    }
    EGLint cfg_attr[] = {
        EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
        EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT,
        EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8,
        EGL_NONE
    };
    EGLConfig ecfg;
    EGLint ncfg = 0;
    eglChooseConfig(dpy, cfg_attr, &ecfg, 1, &ncfg);
    EGLint ctx_attr[] = {
        EGL_CONTEXT_MAJOR_VERSION, 3,
        EGL_CONTEXT_MINOR_VERSION, 3,
        EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,
        EGL_NONE
    };
    EGLContext ctx = eglCreateContext(dpy, ecfg, EGL_NO_CONTEXT, ctx_attr);
    if (ctx == EGL_NO_CONTEXT || !eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx)) {
        std::fprintf(stderr, "EGL context creation failed\n");
        return 1;
    }
    std::printf("GL_RENDERER : %s\n", reinterpret_cast<const char*>(glGetString(GL_RENDERER)));
    std::printf("GL_VERSION  : %s\n", reinterpret_cast<const char*>(glGetString(GL_VERSION)));

    /* Load .rbscene using the exact same C++ loader */
    Arena perm;
    arena_init(&perm, 256ull * 1024ull * 1024ull);
    Scene scene{};
    if (!scene_load(&scene, &perm, scene_path)) {
        std::fprintf(stderr, "Failed to load scene %s\n", scene_path);
        return 1;
    }

    /* Upload textures with precomputed mips + 8x anisotropy */
    std::vector<GLuint> gpu_tex(scene.texture_count, 0);
    for (uint32_t ti = 0; ti < scene.texture_count; ++ti) {
        const Texture& t = scene.textures[ti];
        GLuint id = 0;
        glGenTextures(1, &id);
        glBindTexture(GL_TEXTURE_2D, id);
        for (uint32_t mi = 0; mi < t.mip_count; ++mi) {
            const TextureMip& m = t.mips[mi];
            glTexImage2D(GL_TEXTURE_2D, static_cast<GLint>(mi), GL_RGBA8,
                         static_cast<GLsizei>(m.width), static_cast<GLsizei>(m.height),
                         0, GL_RGBA, GL_UNSIGNED_BYTE, m.pixels);
        }
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, static_cast<GLint>(t.mip_count - 1));
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, t.mip_count > 1 ? GL_LINEAR_MIPMAP_NEAREST : GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
        glTexParameterf(GL_TEXTURE_2D, GL_TEXTURE_MAX_ANISOTROPY_EXT, 8.0f);
        gpu_tex[ti] = id;
    }

    /* Upload meshes (interleaved AoS vertex buffer for standard GL vertex fetch) */
    std::vector<GpuMesh> gpu_meshes(scene.mesh_count);
    for (uint32_t mi = 0; mi < scene.mesh_count; ++mi) {
        const MeshSoA& m = scene.meshes[mi];
        std::vector<float> vdata(static_cast<size_t>(m.vertex_count) * 12u);
        for (uint32_t vi = 0; vi < m.vertex_count; ++vi) {
            float* v = &vdata[static_cast<size_t>(vi) * 12u];
            v[0] = m.pos_x[vi]; v[1] = m.pos_y[vi]; v[2] = m.pos_z[vi];
            v[3] = m.norm_x[vi]; v[4] = m.norm_y[vi]; v[5] = m.norm_z[vi];
            v[6] = m.tan_x[vi]; v[7] = m.tan_y[vi]; v[8] = m.tan_z[vi]; v[9] = m.tan_w[vi];
            v[10] = m.uv_u[vi]; v[11] = m.uv_v[vi];
        }
        GpuMesh& gm = gpu_meshes[mi];
        gm.index_count = static_cast<GLsizei>(m.index_count);
        gm.material_index = m.material_index;
        glGenVertexArrays(1, &gm.vao);
        glGenBuffers(1, &gm.vbo);
        glGenBuffers(1, &gm.ebo);
        glBindVertexArray(gm.vao);
        glBindBuffer(GL_ARRAY_BUFFER, gm.vbo);
        glBufferData(GL_ARRAY_BUFFER, vdata.size() * sizeof(float), vdata.data(), GL_STATIC_DRAW);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, gm.ebo);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, static_cast<size_t>(m.index_count) * sizeof(uint32_t), m.indices, GL_STATIC_DRAW);
        glEnableVertexAttribArray(0); glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 48, (void*)0);
        glEnableVertexAttribArray(1); glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 48, (void*)12);
        glEnableVertexAttribArray(2); glVertexAttribPointer(2, 4, GL_FLOAT, GL_FALSE, 48, (void*)24);
        glEnableVertexAttribArray(3); glVertexAttribPointer(3, 2, GL_FLOAT, GL_FALSE, 48, (void*)40);
    }

    /* Framebuffers: linear RGBA16F scene FBO + RGBA8 final FXAA FBO */
    GLuint fbo_hdr = 0, tex_hdr = 0, rbo_depth = 0;
    glGenFramebuffers(1, &fbo_hdr);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo_hdr);
    glGenTextures(1, &tex_hdr);
    glBindTexture(GL_TEXTURE_2D, tex_hdr);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, width, height, 0, GL_RGBA, GL_FLOAT, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex_hdr, 0);
    glGenRenderbuffers(1, &rbo_depth);
    glBindRenderbuffer(GL_RENDERBUFFER, rbo_depth);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, width, height);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, rbo_depth);

    GLuint fbo_out = 0, tex_out = 0;
    glGenFramebuffers(1, &fbo_out);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo_out);
    glGenTextures(1, &tex_out);
    glBindTexture(GL_TEXTURE_2D, tex_out);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, width, height, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex_out, 0);

    GLuint prog_sky = link_program(SKY_VS, SKY_FS);
    GLuint prog_fwd = link_program(FWD_VS, FWD_FS);
    GLuint prog_fxaa = link_program(FXAA_VS, FXAA_FS);
    GLuint empty_vao = 0;
    glGenVertexArrays(1, &empty_vao);

    /* Upload static light uniforms */
    glUseProgram(prog_fwd);
    int lcnt = std::min<int>(scene.light_count, 8);
    glUniform1i(glGetUniformLocation(prog_fwd, "u_light_count"), lcnt);
    glUniform1i(glGetUniformLocation(prog_fwd, "u_albedo"), 0);
    glUniform1i(glGetUniformLocation(prog_fwd, "u_normal"), 1);
    glUniform1i(glGetUniformLocation(prog_fwd, "u_emiss"), 2);
    for (int i = 0; i < lcnt; ++i) {
        const Light& L = scene.lights[i];
        char name[64];
        std::snprintf(name, sizeof(name), "u_light_type[%d]", i);
        glUniform1i(glGetUniformLocation(prog_fwd, name), L.type == RB_LIGHT_DIRECTIONAL ? 0 : 1);
        float px = L.pos_or_dir[0], py = L.pos_or_dir[1], pz = L.pos_or_dir[2];
        if (L.type == RB_LIGHT_DIRECTIONAL) {
            float l = std::sqrt(px*px + py*py + pz*pz);
            if (l > 1e-6f) { px /= l; py /= l; pz /= l; }
        }
        std::snprintf(name, sizeof(name), "u_light_pos[%d]", i);
        glUniform3f(glGetUniformLocation(prog_fwd, name), px, py, pz);
        std::snprintf(name, sizeof(name), "u_light_col[%d]", i);
        glUniform3f(glGetUniformLocation(prog_fwd, name), L.color[0], L.color[1], L.color[2]);
        std::snprintf(name, sizeof(name), "u_light_int[%d]", i);
        glUniform1f(glGetUniformLocation(prog_fwd, name), L.intensity);
    }
    GLint u_vp = glGetUniformLocation(prog_fwd, "u_vp");
    GLint u_cam = glGetUniformLocation(prog_fwd, "u_cam_pos");
    GLint u_bc = glGetUniformLocation(prog_fwd, "u_base_color");
    GLint u_ha = glGetUniformLocation(prog_fwd, "u_has_albedo");
    GLint u_hn = glGetUniformLocation(prog_fwd, "u_has_normal");
    GLint u_he = glGetUniformLocation(prog_fwd, "u_has_emiss");
    GLint u_ac = glGetUniformLocation(prog_fwd, "u_alpha_cut");

    glUseProgram(prog_fxaa);
    glUniform1i(glGetUniformLocation(prog_fxaa, "u_col"), 0);
    glUniform2f(glGetUniformLocation(prog_fxaa, "u_inv_size"), 1.0f / width, 1.0f / height);

    glViewport(0, 0, width, height);
    const float aspect = static_cast<float>(width) / static_cast<float>(height);
    const Mat4 proj = mat4_perspective(1.04719755f, aspect, 0.1f, 100.0f);

    std::vector<double> times;
    times.reserve(static_cast<size_t>(frames));
    const int total = warmup + frames;
    FILE* csv = csv_path ? std::fopen(csv_path, "w") : nullptr;
    if (csv) std::fprintf(csv, "frame,render_ms\n");

    for (int f = 0; f < total; ++f) {
        const float t = static_cast<float>(f) * (1.0f / 60.0f);
        const float angle = t * 0.35f;
        const float ex = std::cos(angle) * 6.0f;
        const float ey = 2.2f + std::sin(angle * 0.5f) * 0.4f;
        const float ez = std::sin(angle) * 6.0f;
        const Mat4 view = mat4_look_at(ex, ey, ez, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f);
        const Mat4 vp = mat4_mul(proj, view);

        auto t0 = std::chrono::steady_clock::now();

        /* Pass 1: Sky + Depth clear */
        glBindFramebuffer(GL_FRAMEBUFFER, fbo_hdr);
        glClear(GL_DEPTH_BUFFER_BIT);
        glDisable(GL_DEPTH_TEST);
        glDisable(GL_CULL_FACE);
        glUseProgram(prog_sky);
        glBindVertexArray(empty_vao);
        glDrawArrays(GL_TRIANGLES, 0, 3);

        /* Pass 2: Forward geometry */
        glEnable(GL_DEPTH_TEST);
        glDepthFunc(GL_LESS);
        glUseProgram(prog_fwd);
        glUniformMatrix4fv(u_vp, 1, GL_FALSE, vp.m);
        glUniform3f(u_cam, ex, ey, ez);
        for (const GpuMesh& gm : gpu_meshes) {
            const Material& mat = scene.materials[gm.material_index];
            if (mat.flags & RB_MAT_DOUBLE_SIDED) glDisable(GL_CULL_FACE);
            else { glEnable(GL_CULL_FACE); glCullFace(GL_BACK); }
            int has_a = (mat.albedo_tex >= 0 && static_cast<uint32_t>(mat.albedo_tex) < scene.texture_count);
            int has_n = (mat.normal_tex >= 0 && static_cast<uint32_t>(mat.normal_tex) < scene.texture_count);
            int has_e = (mat.emissive_tex >= 0 && static_cast<uint32_t>(mat.emissive_tex) < scene.texture_count);
            glUniform4fv(u_bc, 1, mat.base_color);
            glUniform1i(u_ha, has_a);
            glUniform1i(u_hn, has_n);
            glUniform1i(u_he, has_e);
            glUniform1i(u_ac, (mat.flags & RB_MAT_ALPHA_CUTOUT) ? 1 : 0);
            if (has_a) { glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, gpu_tex[mat.albedo_tex]); }
            if (has_n) { glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D, gpu_tex[mat.normal_tex]); }
            if (has_e) { glActiveTexture(GL_TEXTURE2); glBindTexture(GL_TEXTURE_2D, gpu_tex[mat.emissive_tex]); }
            glBindVertexArray(gm.vao);
            glDrawElements(GL_TRIANGLES, gm.index_count, GL_UNSIGNED_INT, nullptr);
        }

        /* Pass 3: FXAA + sRGB gamma */
        glBindFramebuffer(GL_FRAMEBUFFER, fbo_out);
        glDisable(GL_DEPTH_TEST);
        glDisable(GL_CULL_FACE);
        glUseProgram(prog_fxaa);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, tex_hdr);
        glBindVertexArray(empty_vao);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glFinish();

        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (f >= warmup) {
            times.push_back(ms);
            if (csv) std::fprintf(csv, "%d,%.6f\n", f - warmup, ms);
        }
    }
    if (csv) std::fclose(csv);

    double sum = 0.0;
    for (double x : times) sum += x;
    double mean = sum / times.size();
    std::sort(times.begin(), times.end());
    std::printf("  Measured frames : %zu (warmup: %d)\n", times.size(), warmup);
    std::printf("  Mean            : %.3f ms (%.1f FPS)\n", mean, 1000.0 / mean);
    std::printf("  p50 / p95 / p99 : %.3f / %.3f / %.3f ms\n",
                percentile(times, 50), percentile(times, 95), percentile(times, 99));
    std::printf("  Min / Max       : %.3f / %.3f ms\n", times.front(), times.back());

    arena_destroy(&perm);
    eglDestroyContext(dpy, ctx);
    eglTerminate(dpy);
    return 0;
}
