// A periodic strip of type is refracted by a moving, backlit spherical lens.
// The CSS poster remains available if the GPU or context is unavailable.
(() => {
  const canvas = document.getElementById("lens");
  const button = document.getElementById("motion");
  const gl = canvas.getContext("webgl", { alpha: false, antialias: false, powerPreference: "low-power" });
  if (!gl) return;
  const program = gl.createProgram();
  function attach(type, source) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    gl.attachShader(program, shader);
    gl.deleteShader(shader);
  }
  attach(gl.VERTEX_SHADER, `
    attribute vec2 position;
    void main() { gl_Position = vec4(position, 0., 1.); }
  `);
  attach(gl.FRAGMENT_SHADER, `
    precision highp float;
    uniform vec2 size;
    uniform float seconds;
    uniform sampler2D word;
    void main() {
      // The radius is proportional to the artwork's height, even in portrait.
      vec2 p = (gl_FragCoord.xy - .5 * size) / (size.y * .27);
      float r = max(length(p), .001);
      float edge = abs(r - 1.);
      vec2 light = vec2(cos(seconds * .78 - .48), sin(seconds * .78 - .48));
      float lit = max(0., dot(p / r, light));
      float arc = .048 + 1.16 * pow(lit, 3.2);
      float halo = .90 * exp(-edge * 59.) + .41 * exp(-edge * 16.)
                 + .21 * exp(-edge * 5.2) + .09 * exp(-edge * 2.2);
      float rim = arc * halo + .065 * pow(lit, 12.) * exp(-edge);
      rim += .018 * exp(-4. * edge);
      rim *= smoothstep(0., .42, 1.85 - abs(p.y));
      vec3 colour = vec3(rim);
      if (abs(p.y) < .99) {
        // Enlarge radial spacing near the limb. A smaller central image and a
        // slight wavelength offset give the lettering its glass-like appearance.
        float bend = 1.15 / (r * r + .68);
        vec2 ray = p * (1. + bend);
        ray.y *= 1. - .24 * exp(-edge * 5.);
        float line = p.y * 84.;
        float jitter = .00135 * sin(line + 1.2 * sin(line * .27 + seconds));
        vec2 uv = vec2(.5 + ray.x * .204 + jitter + seconds * .116,
                       .5 - ray.y * .408);
        float spread = .003 + .004 * exp(-edge * 4.);
        vec2 offset = vec2(spread, .004 * sin(2. * line));
        vec3 ink = vec3(texture2D(word, uv - offset).a,
                        texture2D(word, uv).a,
                        texture2D(word, uv + offset).a);
        float scan = .91 + .09 * sin(line);
        colour += mix(ink, vec3(ink.g), .20) * scan * (.55 - .20 * exp(-edge * 4.));
      }
      gl_FragColor = vec4(colour, 1.);
    }
  `);
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) return;
  gl.useProgram(program);
  const triangle = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, triangle);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  const position = gl.getAttribLocation(program, "position");
  gl.enableVertexAttribArray(position);
  gl.vertexAttribPointer(position, 2, gl.FLOAT, false, 0, 0);

  const strip = document.createElement("canvas");
  strip.width = 1024;
  strip.height = 512;
  const ctx = strip.getContext("2d");
  ctx.fillStyle = "white";
  ctx.textAlign = "center";
  ctx.font = "500 282px Arial, sans-serif";
  ctx.filter = "blur(7px)";
  ctx.fillText("SFT Diff", 512, 349, 926);
  gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, strip);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  const size = gl.getUniformLocation(program, "size");
  const seconds = gl.getUniformLocation(program, "seconds");
  const preference = matchMedia("(prefers-reduced-motion: reduce)");
  let visible = true;
  let paused = preference.matches;
  let elapsed = 0;
  let last = 0;
  let pending;
  function paint() {
    gl.uniform1f(seconds, elapsed);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }
  function frame(time) {
    if (!last || time - last >= 1000 / 30 - 1) {
      if (last) elapsed += Math.min(time - last, 100) / 1000;
      last = time;
      paint();
    }
    pending = requestAnimationFrame(frame);
  }
  function update() {
    cancelAnimationFrame(pending);
    last = 0;
    if (!paused && visible && !document.hidden) pending = requestAnimationFrame(frame);
    button.classList.toggle("paused", paused);
    button.dataset.ia = paused ? "startMotion" : "stopMotion";
    const english = document.documentElement.lang === "en";
    button.setAttribute("aria-label", paused ? (english ? "Play animation" : "播放动画") :
      (english ? "Pause animation" : "暂停动画"));
  }
  function resize() {
    const scale = Math.min(1.5, devicePixelRatio, gl.getParameter(gl.MAX_VIEWPORT_DIMS)[0] / canvas.clientWidth);
    canvas.width = Math.round(canvas.clientWidth * scale);
    canvas.height = Math.round(canvas.clientHeight * scale);
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.uniform2f(size, canvas.width, canvas.height);
    paint();
  }
  new ResizeObserver(resize).observe(canvas);
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    update();
  }).observe(canvas);
  document.addEventListener("visibilitychange", update);
  preference.addEventListener("change", () => { paused = preference.matches; update(); });
  button.addEventListener("click", () => { paused = !paused; update(); });
  canvas.addEventListener("webglcontextlost", () => {
    cancelAnimationFrame(pending);
    canvas.hidden = true;
    button.hidden = true;
  });
  resize();
  canvas.classList.add("ready");
  button.hidden = false;
  update();
})();
