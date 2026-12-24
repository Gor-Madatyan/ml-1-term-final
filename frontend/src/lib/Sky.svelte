<script lang="ts">
  import { Spring, prefersReducedMotion } from 'svelte/motion'

  /** 0 is a storm, 1 is a clear day. */
  let { mood }: { mood: number } = $props()

  const eased = new Spring(0.5, { stiffness: 0.03, damping: 0.6 })
  $effect(() => {
    eased.set(mood, { instant: prefersReducedMotion.current })
  })

  const vertex = 'attribute vec2 p; void main() { gl_Position = vec4(p, 0.0, 1.0); }'
  const fragment = `
    precision highp float;
    uniform vec2 size;
    uniform float time;
    uniform float mood;

    float hash(vec2 p) {
      p = fract(p * vec2(123.34, 456.21));
      p += dot(p, p + 45.32);
      return fract(p.x * p.y);
    }
    float noise(vec2 p) {
      vec2 i = floor(p), f = fract(p);
      f = f * f * (3.0 - 2.0 * f);
      return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x),
                 mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
    }
    float clouds(vec2 p) {
      float sum = 0.0, weight = 0.5;
      for (int i = 0; i < 5; i++) {
        sum += weight * noise(p);
        p = mat2(1.6, 1.2, -1.2, 1.6) * p;
        weight *= 0.5;
      }
      return sum;
    }
    void main() {
      vec2 uv = gl_FragCoord.xy / size;
      vec2 p = gl_FragCoord.xy / size.y;
      vec3 top = mix(vec3(0.18, 0.176, 0.32), vec3(0.04, 0.29, 0.58), mood);
      vec3 low = mix(vec3(0.34, 0.33, 0.51), vec3(0.25, 0.60, 0.87), mood);
      vec3 color = mix(low, top, smoothstep(0.0, 0.75, uv.y));

      // The plane flies left, so the air moves right. Storms are faster and denser.
      float speed = time * mix(0.075, 0.04, mood);
      float far = clouds(vec2(p.x * 1.3 - speed, p.y * 2.6));
      float near = clouds(vec2(p.x * 2.4 - speed * 2.6, p.y * 4.4 + 7.0) + far);
      float cover = mix(0.36, 0.52, mood);
      float amount = smoothstep(cover, cover + 0.34, far) * 0.55
                   + smoothstep(cover + 0.06, cover + 0.36, near) * 0.5;
      // Thin the clouds behind the headline so white text stays readable.
      amount *= mix(1.0, 0.16, smoothstep(0.32, 0.68, uv.y));
      vec3 cloud = mix(vec3(0.50, 0.49, 0.64), vec3(1.0), mood);
      gl_FragColor = vec4(mix(color, cloud, clamp(amount, 0.0, 0.9)), 1.0);
    }`

  function paint(canvas: HTMLCanvasElement) {
    const gl = canvas.getContext('webgl', { antialias: false })
    if (!gl) return // the CSS background stays visible

    const program = gl.createProgram()
    for (const [type, source] of [
      [gl.VERTEX_SHADER, vertex],
      [gl.FRAGMENT_SHADER, fragment],
    ] as const) {
      const shader = gl.createShader(type)!
      gl.shaderSource(shader, source)
      gl.compileShader(shader)
      gl.attachShader(program, shader)
    }
    gl.linkProgram(program)
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) return
    gl.useProgram(program)
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer())
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW)
    const position = gl.getAttribLocation(program, 'p')
    gl.enableVertexAttribArray(position)
    gl.vertexAttribPointer(position, 2, gl.FLOAT, false, 0, 0)
    const size = gl.getUniformLocation(program, 'size')
    const time = gl.getUniformLocation(program, 'time')
    const moodUniform = gl.getUniformLocation(program, 'mood')

    let frame = 0
    let visible = true
    let width = 0
    let height = 0
    const still = prefersReducedMotion.current

    const draw = (now: number) => {
      if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width
        canvas.height = height
      }
      gl.viewport(0, 0, width, height)
      gl.uniform2f(size, width, height)
      gl.uniform1f(time, still ? 40 : 40 + now / 1000)
      gl.uniform1f(moodUniform, eased.current)
      gl.drawArrays(gl.TRIANGLES, 0, 3)
      if (visible && !still) frame = requestAnimationFrame(draw)
    }
    const redraw = () => {
      cancelAnimationFrame(frame)
      frame = requestAnimationFrame(draw)
    }

    // Clouds are soft, so half resolution looks the same and costs far less.
    const resize = new ResizeObserver(() => {
      width = Math.max(1, Math.round(canvas.clientWidth / 2))
      height = Math.max(1, Math.round(canvas.clientHeight / 2))
      redraw()
    })
    resize.observe(canvas)
    const onscreen = new IntersectionObserver(([entry]) => {
      visible = entry!.isIntersecting
      if (visible) redraw()
    })
    onscreen.observe(canvas)
    $effect(() => {
      eased.current
      if (still) redraw()
    })

    return () => {
      cancelAnimationFrame(frame)
      resize.disconnect()
      onscreen.disconnect()
    }
  }
</script>

<canvas {@attach paint} aria-hidden="true"></canvas>

<style>
  canvas {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    background: linear-gradient(#1f3f73, #4b6ea6);
  }
</style>
