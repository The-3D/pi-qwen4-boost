---
name: qwen4-visual-debug
description: Quantitative root-cause debugging workflow for visual, rendering, material/texture-blending, lighting/shadow, camera, GLSL/WGSL shader, Canvas, and CSS/UI layout artifacts. Activate whenever fixing visual defects, harsh seams/transitions, color/exposure banding, z-fighting, clipping, or layout glitches.
---

# Visual, Shader, 3D & UI Root-Cause Debugging Protocol

**When to Apply:** Use this protocol whenever the user reports a visual, rendering, shader, material-transition, lighting/shadow, camera, Canvas, or CSS/layout defect. Do **NOT** nudge constants (`0.2 -> 0.4 -> 0.6`) by trial and error.

## 1. Trace the Full End-to-End Signal Chain Before Editing Any Number

Tweaking an upstream threshold or `smoothstep` edge fails whenever a downstream stage re-sharpens, clamps, or overrides the signal. Before modifying code, write down the complete pipeline from raw input to final pixel (`input -> coordinate/domain warp -> band/weight function -> height/contrast modifier -> normalization -> color-space/tone-map`) and check the five primary root causes:

1. **Downstream Weight-Crushing & Sharp Renormalization (Multi-Material / Terrain / Splatting Shaders)**:
   - Raising weights to an exponent (`pow(w, sharpness)` with `sharpness > 1.5`), subtracting a height-blend offset with a narrow `depth` (`max(heightSample + weight - maxWeight, 0.0)` where `depth` is smaller than texture height variance), or chaining nested `smoothstep`/`clamp` calls collapses a wide upstream ramp back into a `2–5 px` hard seam once renormalized (`w /= sum(w)`).
   - **Fix**: Widen or remove the downstream contrast crusher (`depth` must exceed local heightmap amplitude; reduce `pow` exponent toward `1.0–1.5`; avoid double-`smoothstep` on already-normalized weights).
2. **Unwarped Geometric Iso-Contours & Steep-Gradient Compression**:
   - Driving `smoothstep(edge0, edge1, worldY)` or `slope = 1.0 - normal.y` directly from unperturbed geometry produces ruler-straight contour bands, and on steep cliffs (`|dy/dx| >> 1`) a `5m` world-height band compresses into `2–3` screen pixels.
   - **Fix**: Break up geometric blend coordinates with multi-octave world-space FBM noise scaled to the transition span (`hBlend = worldY + fbm(worldPos.xz * freq) * amp`), and widen angular/slope blend intervals (`0.25..0.65` rather than tight `0.48..0.52` steps).
3. **UV Discontinuity & Mipmap Derivative Seams (`dFdx` / `dFdy`)**:
   - Branching UVs, hard triplanar axis switches, `fract()` atlas wrapping, or discontinuous procedural UVs cause `2x2` pixel-quad derivative spikes that drop the GPU sampler to its coarsest `1x1` mip level — drawing a 1-pixel dark/blocky line along the boundary.
   - **Fix**: Sample with explicit continuous derivatives (`textureGrad(tex, wrappedUv, dFdx(continuousUv), dFdy(continuousUv))`) and smooth normalized triplanar weights.
4. **Color-Space, Premultiplied-Alpha & Quantization Banding**:
   - Mixing sRGB-encoded albedo values with linear lighting without consistent sRGB-to-linear conversion, blending straight alpha as premultiplied (causing dark halos on translucent edges), or 8-bit Mach banding across shallow gradients (add linear-space interpolation + subtle interleaved-gradient dither).
5. **CSS / UI Layout, Stacking Contexts & HiDPI Canvas Scaling**:
   - Flex/grid child overflow (`min-width: 0` / `min-height: 0` omitted), `z-index` isolated inside a parent stacking context (`transform`, `filter`, `backdrop-filter`, `opacity < 1`), clipped overlays (`overflow: hidden` on ancestors), or blurry `<canvas>` backing stores (`canvas.width = Math.round(clientWidth * devicePixelRatio)`).

## 2. Measure Smoothness & Detail Quantitatively (`capture` ROI Crops + `sampleTransect`)

A full `1920x1080` screenshot compresses `~60x60` screen pixels into a single vision token, blurring `5–20 px` seams, borders, and mipmap lines before you can see them. When self-verifying visual fixes in `verify_probe(runtime="browser", code="...")`:

1. **Measure Pixel Gradients Numerically (`sampleTransect`)**:
   - Sample across the target transition or boundary:
     ```js
     const t = await sampleTransect(760, 540, 1160, 540, { steps: 80, label: "material_seam" });
     console.log(t.regime, "widthPx=", t.transitionWidthPx, "sharpness=", t.sharpnessRatio, "maxJumpAt=", t.maxJumpAt);
     ```
   - Interpret metrics objectively:
     - `regime === "sharp"` (`sharpnessRatio >= 0.35` or `transitionWidthPx < 8px`): a hard step seam is still active.
     - `regime === "smooth"` (`sharpnessRatio < 0.16` and wide `transitionWidthPx`): rendered pixel colors transition gradually across the boundary.
2. **Capture Native-Pixel Zoomed ROI Crops (`capture(label, { clip })`)**:
   - Center a `320x320` or `480x480` native-pixel crop directly on the boundary (or on `t.maxJumpAt`) for **`10x–20x` higher spatial ViT resolution** alongside one overview shot:
     ```js
     await capture("overview");
     await capture("seam_zoom", {
       clip: { x: t.maxJumpAt.x - 160, y: t.maxJumpAt.y - 160, width: 320, height: 320 },
     });
     ```
3. **False-Color Diagnostic Isolation (Mandatory If Attempt #1 Did Not Fix It)**:
   - If one edit failed to smooth or fix a shader/canvas artifact, temporarily render the raw blend weight / mask / normal directly as pure RGB (`vec4(weights.rgb, 1.0)`), verify via `sampleTransect` + zoomed `capture` that the raw mathematical ramp itself is wide and continuous without texture noise hiding the seam, then restore full shading and run one final zoomed confirmation.
