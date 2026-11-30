import { useEffect, useRef } from 'react'

export type DesertTheme = 'light' | 'dark'

interface RgbColor {
  r: number
  g: number
  b: number
}

interface DesertPalette {
  sandTrough: RgbColor
  sandMid: RgbColor
  sandCrest: RgbColor
  sunTint: RgbColor
  wormHighlight: RgbColor
  wormOchre: RgbColor
  wormShadow: RgbColor
  wormDeepShadow: RgbColor
  trenchShadow: RgbColor
  beamComposite: GlobalCompositeOperation
  beamBloomInner: string
  beamBloomMid: string
  beamBloomOuter: string
  beamShaftEdge: string
  beamShaftMid: string
  beamShaftCenter: string
  beamAlphaScale: number
  dustAlpha: number
}

const DARK_PALETTE: DesertPalette = {
  sandTrough: { r: 74, g: 80, b: 90 },
  sandMid: { r: 136, g: 143, b: 154 },
  sandCrest: { r: 208, g: 214, b: 224 },
  sunTint: { r: 222, g: 229, b: 240 },
  wormHighlight: { r: 220, g: 226, b: 235 },
  wormOchre: { r: 128, g: 135, b: 146 },
  wormShadow: { r: 44, g: 49, b: 58 },
  wormDeepShadow: { r: 20, g: 23, b: 28 },
  trenchShadow: { r: 38, g: 42, b: 50 },
  beamComposite: 'screen',
  beamBloomInner: '220, 228, 240',
  beamBloomMid: '190, 200, 216',
  beamBloomOuter: 'rgba(190, 200, 216, 0)',
  beamShaftEdge: 'rgba(210, 218, 232, 0)',
  beamShaftMid: '210, 218, 232',
  beamShaftCenter: '230, 236, 246',
  beamAlphaScale: 0.72,
  dustAlpha: 0.28,
}

const LIGHT_PALETTE: DesertPalette = {
  sandTrough: { r: 204, g: 199, b: 190 },
  sandMid: { r: 168, g: 162, b: 152 },
  sandCrest: { r: 122, g: 116, b: 108 },
  sunTint: { r: 176, g: 166, b: 146 },
  wormHighlight: { r: 214, g: 208, b: 198 },
  wormOchre: { r: 148, g: 140, b: 128 },
  wormShadow: { r: 88, g: 83, b: 76 },
  wormDeepShadow: { r: 46, g: 44, b: 40 },
  trenchShadow: { r: 112, g: 107, b: 99 },
  beamComposite: 'source-over',
  beamBloomInner: '234, 226, 206',
  beamBloomMid: '222, 212, 192',
  beamBloomOuter: 'rgba(222, 212, 192, 0)',
  beamShaftEdge: 'rgba(232, 224, 204, 0)',
  beamShaftMid: '232, 224, 204',
  beamShaftCenter: '242, 236, 220',
  beamAlphaScale: 0.62,
  dustAlpha: 0.28,
}

interface Dot {
  baseX: number
  baseY: number
  primaryPhase: number
  secondaryPhase: number
  regionMask: number
  microGrain: number
  grainScale: number
  rand1: number
  rand2: number
  seed: number
}

interface WormSegment {
  x: number
  y: number
  dirX: number
  dirY: number
  nx: number
  ny: number
  radius: number
  vis: number
}

interface SwallowEvent {
  x: number
  y: number
  startedAtMs: number
  maxRadius: number
  eruptDustDone: boolean
}

interface ActiveSwallow {
  x: number
  y: number
  prog: number
  funnel: number
  mawR: number
  mawVis: number
  gulpSuction: number
  crater: number
  maxBound: number
  maxBoundSq: number
}

interface PendingSwallow {
  x: number
  y: number
  armedAtMs: number
  fromHold: boolean
}

interface BreachHole {
  x: number
  y: number
  openedAtMs: number
  closedAtMs: number | null
  strength: number
}

interface WakePoint {
  x: number
  y: number
  dirX: number
  dirY: number
  nx: number
  ny: number
  radius: number
  createdAtMs: number
}

interface ActiveWake {
  x: number
  y: number
  dirX: number
  dirY: number
  nx: number
  ny: number
  life: number
  halfWidth: number
  maxBound: number
}

interface DustParticle {
  x: number
  y: number
  vx: number
  vy: number
  size: number
  life: number
  maxLife: number
}

interface Capsule {
  k: number
  ax: number
  ay: number
  abX: number
  abY: number
  invAbLenSq: number
  rA: number
  rDiff: number
  visA: number
  visDiff: number
  dirX: number
  dirY: number
  maxR: number
  maxRSq: number
  minX: number
  maxX: number
  minY: number
  maxY: number
}

const SPACING = 10.5

// Directional Arrakis sunlight (upper-left) for true 3D cylindrical shading & cast shadow
const SUN_X = -0.6
const SUN_Y = -0.58
const SUN_Z = 0.55

// Desert wind vector (blows sand sideways across the dunes & off the worm's flanks)
const WIND_X = 0.86
const WIND_Y = 0.51

// Distant high-altitude cylindrical sandworm parameters
const BODY_SEGMENTS = 44
const SEG_SPACING = 10.5
const PLATE_PERIOD_PX = 13.5
const WAKE_LIFESPAN_MS = 3800
const MAX_WAKE_POINTS = 72
const WAKE_MIN_SEPARATION_SQ = 14 * 14
const WAKE_LONG_SIGMA_SQ = 2 * 26 * 26
const MAX_DUST = 220
const SWALLOW_DURATION_MS = 2250

const INTERACTIVE_SELECTOR =
  'button, a, input, textarea, select, label, [role="button"], .panel, .dropdown'

function hash2D(x: number, y: number): number {
  const s = Math.sin(x * 127.1 + y * 311.7) * 43758.5453123
  return s - Math.floor(s)
}

function valueNoise2D(x: number, y: number): number {
  const ix = Math.floor(x)
  const iy = Math.floor(y)
  const fx = x - ix
  const fy = y - iy
  const ux = fx * fx * (3 - 2 * fx)
  const uy = fy * fy * (3 - 2 * fy)
  const a = hash2D(ix, iy)
  const b = hash2D(ix + 1, iy)
  const c = hash2D(ix, iy + 1)
  const d = hash2D(ix + 1, iy + 1)
  return a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy
}

function fbm2D(x: number, y: number): number {
  let sum = 0
  let amp = 0.52
  let freq = 1
  for (let o = 0; o < 3; o += 1) {
    sum += valueNoise2D(x * freq, y * freq) * amp
    freq *= 2.07
    amp *= 0.48
  }
  return sum
}

function asymmetricDuneWave(phase: number): number {
  const p = phase - Math.floor(phase)
  if (p < 0.72) {
    return Math.pow(p / 0.72, 1.35)
  }
  return Math.pow(1 - (p - 0.72) / 0.28, 2.1)
}

function computeSegmentRadius(s: number): number {
  const rearSubmerge = s < 0.7 ? 1 : 1 - ((s - 0.7) / 0.3) * 0.28
  return 26 * rearSubmerge
}

function plateHeightProfile(distPx: number): number {
  const raw = distPx / PLATE_PERIOD_PX
  const p = raw - Math.floor(raw)
  if (p < 0.22) {
    return 0.36 + (p / 0.22) * 0.14
  }
  if (p < 0.84) {
    const u = (p - 0.22) / 0.62
    return 0.5 + Math.pow(u, 0.78) * 0.5
  }
  const d = (p - 0.84) / 0.16
  return 1.0 - d * d * 0.64
}

interface DesertBackgroundProps {
  theme: DesertTheme
}

export function DesertBackground({ theme }: DesertBackgroundProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const themeRef = useRef<DesertTheme>(theme)
  const redrawStaticRef = useRef<(() => void) | null>(null)

  useEffect(() => {
    themeRef.current = theme
    redrawStaticRef.current?.()
  }, [theme])

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return

    let ctx: CanvasRenderingContext2D | null = null
    try {
      ctx = canvas.getContext('2d')
    } catch {
      return
    }
    if (!ctx) return

    const context = ctx
    const prefersReducedMotion =
      typeof window.matchMedia === 'function'
        ? window.matchMedia('(prefers-reduced-motion: reduce)')
        : null

    const isReducedMotion = () => Boolean(prefersReducedMotion?.matches)

    let width = 0
    let height = 0
    let dots: Dot[] = []
    let animationFrameId: number | null = null

    const mouse = { x: -1000, y: -1000 }
    const lastMouse = { x: -1000, y: -1000 }
    let velocity = 0

    // Living colossus state
    let isDragging = false
    let wormActive = false
    let wormDiving = false
    let wormDiveProgress = 0
    let totalDraggedDist = 0
    let hasInitialHeading = false
    let headDirX = 1
    let headDirY = 0
    let wormSpeed = 0
    let wormSegments: WormSegment[] = []

    // Idle-stop swallow detection while holding down
    let stillTime = 0
    const lastStillCheckPos = { x: 0, y: 0 }
    let swallowedWhileHolding = false
    const swallowLockPos = { x: 0, y: 0 }

    // Vertical Dune swallow animations
    let swallowEvents: SwallowEvent[] = []
    let pendingSwallow: PendingSwallow | null = null
    let diveTarget: { x: number; y: number } | null = null

    // Breach hole state
    let breachHole: BreachHole | null = null

    // Soft desert wake behind the worm
    let wakePoints: WakePoint[] = []
    let lastWakePoint: WakePoint | null = null
    let dustParticles: DustParticle[] = []
    let lastFrameTime = 0

    function spawnSandDust(
      x: number,
      y: number,
      dirX: number,
      dirY: number,
      radius: number,
      count: number,
    ) {
      const nx = -dirY
      const ny = dirX
      for (let i = 0; i < count; i += 1) {
        const side = Math.random() < 0.5 ? -1 : 1
        const lateralSpeed = side * (18 + Math.random() * 44)
        const trailSpeed = -(8 + Math.random() * 24)
        const offset = radius * (0.75 + Math.random() * 0.55)
        dustParticles.push({
          x: x + nx * side * offset + (Math.random() - 0.5) * 14,
          y: y + ny * side * offset + (Math.random() - 0.5) * 14,
          vx: nx * lateralSpeed + dirX * trailSpeed + WIND_X * (28 + Math.random() * 26),
          vy: ny * lateralSpeed + dirY * trailSpeed + WIND_Y * (28 + Math.random() * 26),
          size: 0.45 + Math.random() * 0.95,
          life: 0,
          maxLife: 0.7 + Math.random() * 1.1,
        })
      }
      if (dustParticles.length > MAX_DUST) {
        dustParticles = dustParticles.slice(dustParticles.length - MAX_DUST)
      }
    }

    function spawnSwallowDust(
      x: number,
      y: number,
      radius: number,
      count: number,
      outward: boolean,
    ) {
      for (let i = 0; i < count; i += 1) {
        const angle = Math.random() * Math.PI * 2
        const cosA = Math.cos(angle)
        const sinA = Math.sin(angle)
        const rStart =
          radius * (outward ? 0.8 + Math.random() * 0.45 : 1.3 + Math.random() * 0.8)
        const radialSpeed = outward
          ? 24 + Math.random() * 54
          : -(22 + Math.random() * 44)
        dustParticles.push({
          x: x + cosA * rStart,
          y: y + sinA * rStart,
          vx: cosA * radialSpeed + WIND_X * (outward ? 24 : 10),
          vy: sinA * radialSpeed + WIND_Y * (outward ? 24 : 10),
          size: 0.5 + Math.random() * 1.15,
          life: 0,
          maxLife: 0.65 + Math.random() * 0.9,
        })
      }
      if (dustParticles.length > MAX_DUST) {
        dustParticles = dustParticles.slice(dustParticles.length - MAX_DUST)
      }
    }

    function spawnWormAt(x: number, y: number) {
      wormSegments = []
      for (let i = 0; i < BODY_SEGMENTS; i += 1) {
        const s = i / (BODY_SEGMENTS - 1)
        wormSegments.push({
          x,
          y,
          dirX: 1,
          dirY: 0,
          nx: 0,
          ny: 1,
          radius: computeSegmentRadius(s),
          vis: 0,
        })
      }
      wormActive = true
      wormDiving = false
      wormDiveProgress = 0
      totalDraggedDist = 0
      hasInitialHeading = false
      wormSpeed = 0
      stillTime = 0
      lastStillCheckPos.x = x
      lastStillCheckPos.y = y
      swallowedWhileHolding = false
      pendingSwallow = null
      diveTarget = null
      lastWakePoint = null
      breachHole = {
        x,
        y,
        openedAtMs: performance.now(),
        closedAtMs: null,
        strength: 1,
      }

      if (!isReducedMotion()) {
        spawnSandDust(x, y, WIND_X, WIND_Y, 18, 14)
      }
    }

    function triggerSwallow(x: number, y: number) {
      const nowMs = performance.now()
      swallowEvents.push({
        x,
        y,
        startedAtMs: nowMs,
        maxRadius: 46,
        eruptDustDone: false,
      })
      if (swallowEvents.length > 3) {
        swallowEvents = swallowEvents.slice(swallowEvents.length - 3)
      }

      if (wormActive) {
        if (totalDraggedDist < 18) {
          wormActive = false
          wormDiving = false
          wormSegments = []
          diveTarget = null
        } else {
          wormDiving = true
          wormDiveProgress = 0
          diveTarget = { x, y }
        }
      }
      if (breachHole && breachHole.closedAtMs === null) {
        breachHole.closedAtMs = nowMs
      }
      if (!isReducedMotion()) {
        spawnSwallowDust(x, y, 24, 18, false)
      }
    }

    function requestSwallowAt(x: number, y: number, fromHold: boolean) {
      if (!wormActive || wormSegments.length === 0 || totalDraggedDist < 18) {
        if (fromHold) {
          swallowedWhileHolding = true
          swallowLockPos.x = x
          swallowLockPos.y = y
        }
        pendingSwallow = null
        triggerSwallow(x, y)
        return
      }

      const head = wormSegments[0]
      if (Math.hypot(x - head.x, y - head.y) <= 24) {
        if (fromHold) {
          swallowedWhileHolding = true
          swallowLockPos.x = x
          swallowLockPos.y = y
        }
        pendingSwallow = null
        triggerSwallow(x, y)
      } else {
        pendingSwallow = {
          x,
          y,
          armedAtMs: performance.now(),
          fromHold,
        }
      }
    }

    function addWakePointIfNeeded(
      x: number,
      y: number,
      dirX: number,
      dirY: number,
      radius: number,
    ) {
      if (lastWakePoint) {
        const dx = x - lastWakePoint.x
        const dy = y - lastWakePoint.y
        if (dx * dx + dy * dy < WAKE_MIN_SEPARATION_SQ) return
      }
      const pt: WakePoint = {
        x,
        y,
        dirX,
        dirY,
        nx: -dirY,
        ny: dirX,
        radius,
        createdAtMs: performance.now(),
      }
      wakePoints.push(pt)
      if (wakePoints.length > MAX_WAKE_POINTS) {
        wakePoints = wakePoints.slice(wakePoints.length - MAX_WAKE_POINTS)
      }
      lastWakePoint = pt
    }

    function updateWorm(dt: number, t: number) {
      const nowMs = performance.now()

      if (breachHole) {
        if (breachHole.closedAtMs !== null) {
          const elapsedClose = nowMs - breachHole.closedAtMs
          breachHole.strength = Math.max(0, 1 - elapsedClose / 1800)
          if (breachHole.strength <= 0.01) {
            breachHole = null
          }
        } else if (!wormActive) {
          breachHole.closedAtMs = nowMs
        }
      }

      if (isDragging) {
        if (swallowedWhileHolding) {
          if (Math.hypot(mouse.x - swallowLockPos.x, mouse.y - swallowLockPos.y) > 32) {
            spawnWormAt(mouse.x, mouse.y)
          }
        } else if (pendingSwallow && pendingSwallow.fromHold) {
          if (Math.hypot(mouse.x - pendingSwallow.x, mouse.y - pendingSwallow.y) > 16) {
            pendingSwallow = null
            stillTime = 0
            lastStillCheckPos.x = mouse.x
            lastStillCheckPos.y = mouse.y
          }
        } else {
          const cursorMove = Math.hypot(
            mouse.x - lastStillCheckPos.x,
            mouse.y - lastStillCheckPos.y,
          )
          if (cursorMove < 5.0) {
            stillTime += dt
          } else {
            stillTime = 0
            lastStillCheckPos.x = mouse.x
            lastStillCheckPos.y = mouse.y
          }
          if (stillTime >= 0.16) {
            requestSwallowAt(mouse.x, mouse.y, true)
          }
        }
      }

      if (!wormActive || wormSegments.length === 0) return

      const head = wormSegments[0]
      let moveX = 0
      let moveY = 0

      if ((isDragging || pendingSwallow) && !wormDiving) {
        const targetX = pendingSwallow ? pendingSwallow.x : mouse.x
        const targetY = pendingSwallow ? pendingSwallow.y : mouse.y
        const toTargetX = targetX - head.x
        const toTargetY = targetY - head.y
        const distToTarget = Math.hypot(toTargetX, toTargetY)

        if (distToTarget > 2.0) {
          const desiredDirX = toTargetX / distToTarget
          const desiredDirY = toTargetY / distToTarget

          if (!hasInitialHeading) {
            headDirX = desiredDirX
            headDirY = desiredDirY
            hasInitialHeading = true
          } else {
            const curAngle = Math.atan2(headDirY, headDirX)
            const targetAngle = Math.atan2(desiredDirY, desiredDirX)
            let angleDiff = targetAngle - curAngle
            while (angleDiff > Math.PI) angleDiff -= Math.PI * 2
            while (angleDiff < -Math.PI) angleDiff += Math.PI * 2

            const maxTurnRate = pendingSwallow ? 7.8 : totalDraggedDist < 50 ? 9.0 : 4.0
            const turnStep =
              Math.sign(angleDiff) * Math.min(Math.abs(angleDiff), maxTurnRate * dt)
            const nextAngle = curAngle + turnStep
            headDirX = Math.cos(nextAngle)
            headDirY = Math.sin(nextAngle)
          }

          const targetSpeed = pendingSwallow
            ? Math.max(230, Math.min(520, distToTarget * 7.2))
            : Math.min(400, distToTarget * 5.6)
          wormSpeed +=
            (targetSpeed - wormSpeed) * Math.min(1, dt * (pendingSwallow ? 14 : 10))
        } else {
          wormSpeed *= Math.exp(-6 * dt)
        }

        const step = Math.min(distToTarget, wormSpeed * dt)
        moveX = headDirX * step
        moveY = headDirY * step
        head.x += moveX
        head.y += moveY

        if (pendingSwallow) {
          const remainDist = Math.hypot(
            pendingSwallow.x - head.x,
            pendingSwallow.y - head.y,
          )
          if (remainDist <= 24 || nowMs - pendingSwallow.armedAtMs > 1600) {
            const sx = pendingSwallow.x
            const sy = pendingSwallow.y
            const wasFromHold = pendingSwallow.fromHold
            pendingSwallow = null
            if (wasFromHold && isDragging) {
              swallowedWhileHolding = true
              swallowLockPos.x = sx
              swallowLockPos.y = sy
            }
            triggerSwallow(sx, sy)
          }
        }
      } else if (wormDiving) {
        if (totalDraggedDist < 18) {
          wormActive = false
          wormDiving = false
          wormSegments = []
          if (breachHole && breachHole.closedAtMs === null) {
            breachHole.closedAtMs = nowMs
          }
          return
        }
        wormDiveProgress += dt * 1.05
        if (diveTarget) {
          const toDx = diveTarget.x - head.x
          const toDy = diveTarget.y - head.y
          const toDist = Math.hypot(toDx, toDy)
          if (toDist > 6) {
            headDirX = headDirX * 0.65 + (toDx / toDist) * 0.35
            headDirY = headDirY * 0.65 + (toDy / toDist) * 0.35
            const len = Math.hypot(headDirX, headDirY) || 1
            headDirX /= len
            headDirY /= len
          }
        }
        const diveSpeed =
          Math.max(85, Math.min(280, wormSpeed * 0.85 + 125)) *
          Math.max(0.28, 1 - wormDiveProgress * 0.48)
        moveX = headDirX * diveSpeed * dt
        moveY = headDirY * diveSpeed * dt
        head.x += moveX
        head.y += moveY
      }

      const stepDist = Math.hypot(moveX, moveY)
      if (stepDist > 0.15) {
        totalDraggedDist += stepDist
        if (!wormDiving && Math.random() < 0.82) {
          spawnSandDust(head.x, head.y, headDirX, headDirY, head.radius, 3)
          if (breachHole && breachHole.closedAtMs === null && Math.random() < 0.45) {
            spawnSandDust(breachHole.x, breachHole.y, headDirX, headDirY, 20, 2)
          }
          const midA = wormSegments[8]
          const midB = wormSegments[18]
          if (midA && midA.vis > 0.3 && Math.random() < 0.55) {
            spawnSandDust(midA.x, midA.y, midA.dirX, midA.dirY, midA.radius, 2)
          }
          if (midB && midB.vis > 0.3 && Math.random() < 0.4) {
            spawnSandDust(midB.x, midB.y, midB.dirX, midB.dirY, midB.radius, 1)
          }
        }
      }

      head.dirX = headDirX
      head.dirY = headDirY
      head.nx = -headDirY
      head.ny = headDirX

      const slitherActivity = Math.min(1, wormSpeed / 150)
      for (let i = 1; i < BODY_SEGMENTS; i += 1) {
        const prev = wormSegments[i - 1]
        const curr = wormSegments[i]
        const dx = curr.x - prev.x
        const dy = curr.y - prev.y
        const dist = Math.hypot(dx, dy)

        if (dist > SEG_SPACING) {
          const inv = 1 / dist
          const tx = -dx * inv
          const ty = -dy * inv
          curr.x = prev.x - tx * SEG_SPACING
          curr.y = prev.y - ty * SEG_SPACING

          if (stepDist > 0.15) {
            const s = i / (BODY_SEGMENTS - 1)
            const slitherAmp = Math.sin(s * Math.PI) * 0.95 * slitherActivity
            const slither = Math.sin(t * 5.6 - i * 0.36) * slitherAmp * dt * 20
            const nx = -ty
            const ny = tx
            curr.x += nx * slither
            curr.y += ny * slither

            const dx2 = curr.x - prev.x
            const dy2 = curr.y - prev.y
            const dist2 = Math.hypot(dx2, dy2) || 1
            curr.x = prev.x + (dx2 / dist2) * SEG_SPACING
            curr.y = prev.y + (dy2 / dist2) * SEG_SPACING
          }

          curr.dirX = (prev.x - curr.x) / SEG_SPACING
          curr.dirY = (prev.y - curr.y) / SEG_SPACING
          curr.nx = -curr.dirY
          curr.ny = curr.dirX
        } else {
          curr.dirX = prev.dirX
          curr.dirY = prev.dirY
          curr.nx = prev.nx
          curr.ny = prev.ny
        }
      }

      if (breachHole && breachHole.closedAtMs === null) {
        const tail = wormSegments[BODY_SEGMENTS - 1]
        if (Math.hypot(tail.x - breachHole.x, tail.y - breachHole.y) > 12) {
          breachHole.closedAtMs = nowMs
        }
      }

      let anyVisible = false
      const maxSurfacedS = Math.min(
        1,
        Math.max(0.08, totalDraggedDist / ((BODY_SEGMENTS - 1) * SEG_SPACING)),
      )
      for (let i = 0; i < BODY_SEGMENTS; i += 1) {
        const s = i / (BODY_SEGMENTS - 1)
        const segDist = i * SEG_SPACING
        const emerged =
          i === 0
            ? Math.min(1, Math.max(0, (totalDraggedDist - 4) / 18))
            : Math.min(1, Math.max(0, (totalDraggedDist - segDist) / 24))
        const naturalArch =
          s < 0.68 ? 1 : Math.pow(Math.max(0, 1 - (s - 0.68) / 0.32), 0.8)
        const diveVis = wormDiving
          ? Math.min(
              1,
              Math.max(0, 1 - (wormDiveProgress - (s / maxSurfacedS) * 0.72) / 0.3),
            )
          : 1
        wormSegments[i].vis = emerged * naturalArch * diveVis
        if (wormSegments[i].vis > 0.01) anyVisible = true
      }

      const wakeSeg = wormSegments[Math.min(8, BODY_SEGMENTS - 1)]
      if (wakeSeg && wakeSeg.vis > 0.3) {
        addWakePointIfNeeded(
          wakeSeg.x,
          wakeSeg.y,
          wakeSeg.dirX,
          wakeSeg.dirY,
          wakeSeg.radius,
        )
      }

      if (wormDiving && !anyVisible) {
        wormActive = false
        wormDiving = false
        wormSegments = []
        if (breachHole && breachHole.closedAtMs === null) {
          breachHole.closedAtMs = nowMs
        }
      }
    }

    function stopDragging(e?: PointerEvent | Event) {
      document.body.classList.remove('worm-dragging')
      if (isDragging) {
        isDragging = false
        if (!swallowedWhileHolding) {
          const sx =
            e && 'clientX' in e && typeof e.clientX === 'number' ? e.clientX : mouse.x
          const sy =
            e && 'clientY' in e && typeof e.clientY === 'number' ? e.clientY : mouse.y
          if (sx > -500 && sy > -500) {
            requestSwallowAt(sx, sy, false)
          }
        }
        swallowedWhileHolding = false
      }
    }

    function initDots() {
      width = window.innerWidth
      height = window.innerHeight
      if (width === 0 || height === 0 || !canvas) return

      const dpr = window.devicePixelRatio || 1
      canvas.width = Math.round(width * dpr)
      canvas.height = Math.round(height * dpr)
      context.setTransform(dpr, 0, 0, dpr, 0, 0)
      canvas.style.width = `${width}px`
      canvas.style.height = `${height}px`

      dots = []
      const seedOffX = 17.3
      const seedOffY = 41.9
      for (let x = SPACING / 2; x < width; x += SPACING) {
        for (let y = SPACING / 2; y < height; y += SPACING) {
          const r1 = hash2D(x, y)
          const r2 = hash2D(x + 19.3, y + 73.1)
          const r3 = hash2D(x + 91.7, y + 37.4)
          const bx = x + (r1 - 0.5) * 3.8
          const by = y + (r2 - 0.5) * 3.8

          const warpX =
            (fbm2D(bx * 0.0042 + seedOffX, by * 0.0042 + seedOffY) - 0.5) * 195
          const warpY =
            (fbm2D(bx * 0.0042 + seedOffX + 53.1, by * 0.0042 + seedOffY + 29.7) - 0.5) *
            195
          const wx = bx + warpX
          const wy = by + warpY

          const primaryPhase = wx * 0.0068 + wy * 0.0043
          const secondaryPhase =
            wx * 0.0029 - wy * 0.0074 + fbm2D(bx * 0.008, by * 0.008) * 1.4
          const regionMask = 0.28 + 0.72 * fbm2D(bx * 0.0028 + 11.4, by * 0.0028 + 82.6)
          const microGrain = fbm2D(bx * 0.017 + 7.2, by * 0.017 + 3.8)

          dots.push({
            baseX: bx,
            baseY: by,
            primaryPhase,
            secondaryPhase,
            regionMask,
            microGrain,
            grainScale: 0.72 + r3 * 0.52,
            rand1: r1,
            rand2: r2,
            seed: r1 * Math.PI * 2,
          })
        }
      }
    }

    function drawFrame(timeMs: number) {
      if (width === 0 || height === 0) return

      const palette = themeRef.current === 'dark' ? DARK_PALETTE : LIGHT_PALETTE
      const {
        sandTrough,
        sandMid,
        sandCrest,
        sunTint,
        wormHighlight,
        wormOchre,
        wormShadow,
        wormDeepShadow,
        trenchShadow,
      } = palette

      const nowMs = performance.now()
      const t = timeMs / 1000
      const dt =
        lastFrameTime > 0 ? Math.min(0.05, (timeMs - lastFrameTime) / 1000) : 0.016
      lastFrameTime = timeMs

      updateWorm(dt, t)

      context.clearRect(0, 0, width, height)

      // Precompute visible worm capsules & bounding boxes
      const capsules: Capsule[] = []
      let bodyMinX = Infinity
      let bodyMaxX = -Infinity
      let bodyMinY = Infinity
      let bodyMaxY = -Infinity

      if (wormActive && wormSegments.length > 1) {
        for (let k = 0; k < BODY_SEGMENTS - 1; k += 1) {
          const a = wormSegments[k]
          const bSeg = wormSegments[k + 1]
          if (a.vis <= 0.01 && bSeg.vis <= 0.01) continue

          const abX = bSeg.x - a.x
          const abY = bSeg.y - a.y
          const abLenSq = abX * abX + abY * abY
          const maxR = Math.max(a.radius, bSeg.radius) * 3.35
          const minX = Math.min(a.x, bSeg.x) - maxR
          const maxX = Math.max(a.x, bSeg.x) + maxR
          const minY = Math.min(a.y, bSeg.y) - maxR
          const maxY = Math.max(a.y, bSeg.y) + maxR

          capsules.push({
            k,
            ax: a.x,
            ay: a.y,
            abX,
            abY,
            invAbLenSq: abLenSq > 0.01 ? 1 / abLenSq : 0,
            rA: a.radius,
            rDiff: bSeg.radius - a.radius,
            visA: a.vis,
            visDiff: bSeg.vis - a.vis,
            dirX: a.dirX,
            dirY: a.dirY,
            maxR,
            maxRSq: maxR * maxR,
            minX,
            maxX,
            minY,
            maxY,
          })

          if (minX < bodyMinX) bodyMinX = minX
          if (maxX > bodyMaxX) bodyMaxX = maxX
          if (minY < bodyMinY) bodyMinY = minY
          if (maxY > bodyMaxY) bodyMaxY = maxY
        }
      }
      const capsuleCount = capsules.length

      // Active vertical Dune swallow events
      const activeSwallows: ActiveSwallow[] = []
      if (swallowEvents.length > 0) {
        const survivingSwallows: SwallowEvent[] = []
        for (let i = 0; i < swallowEvents.length; i += 1) {
          const sw = swallowEvents[i]
          const elapsed = nowMs - sw.startedAtMs
          if (elapsed > SWALLOW_DURATION_MS) continue
          survivingSwallows.push(sw)
          if (elapsed < 0) continue

          const prog = Math.min(1, elapsed / SWALLOW_DURATION_MS)

          let funnel = 0
          if (prog < 0.14) {
            funnel = Math.sin((prog / 0.14) * Math.PI * 0.5)
          } else if (prog < 0.26) {
            funnel = 1 - (prog - 0.14) / 0.12
          }

          let mawR = 0
          let mawVis = 0
          let gulpSuction = 0
          if (prog >= 0.08 && prog <= 0.72) {
            if (prog < 0.3) {
              const u = (prog - 0.08) / 0.22
              const ease = 1 - Math.pow(1 - u, 3)
              mawR = 10 + (sw.maxRadius - 10) * ease
              mawVis = Math.min(1, u * 2.6)
              if (!sw.eruptDustDone && u > 0.25 && !isReducedMotion()) {
                sw.eruptDustDone = true
                spawnSwallowDust(sw.x, sw.y, sw.maxRadius, 34, true)
              }
            } else if (prog < 0.48) {
              const u = (prog - 0.3) / 0.18
              mawR = sw.maxRadius * (1 + 0.06 * Math.sin(u * Math.PI * 2))
              mawVis = 1
              gulpSuction = u * 0.45
            } else {
              const u = (prog - 0.48) / 0.24
              const clampEase = 1 - Math.pow(u, 1.85)
              mawR = Math.max(4, sw.maxRadius * clampEase)
              mawVis = Math.max(0, 1 - Math.pow(u, 2.2))
              gulpSuction = Math.sin(u * Math.PI) * 1.15
              if (Math.random() < 0.35 && !isReducedMotion()) {
                spawnSwallowDust(sw.x, sw.y, mawR + 12, 2, false)
              }
            }
          }

          let crater = 0
          if (prog > 0.64) {
            const u = (prog - 0.64) / 0.36
            crater = Math.pow(1 - u, 1.5)
          }

          const maxBound = Math.max(96, mawR * 2.85)
          activeSwallows.push({
            x: sw.x,
            y: sw.y,
            prog,
            funnel,
            mawR,
            mawVis,
            gulpSuction,
            crater,
            maxBound,
            maxBoundSq: maxBound * maxBound,
          })
        }
        swallowEvents = survivingSwallows
      }
      const activeSwallowCount = activeSwallows.length

      // Soft trailing sand depression behind the worm
      const activeWake: ActiveWake[] = []
      let wakeMinX = Infinity
      let wakeMaxX = -Infinity
      let wakeMinY = Infinity
      let wakeMaxY = -Infinity

      if (wakePoints.length > 0) {
        const surviving: WakePoint[] = []
        for (let i = 0; i < wakePoints.length; i += 1) {
          const pt = wakePoints[i]
          const elapsed = nowMs - pt.createdAtMs
          if (elapsed > WAKE_LIFESPAN_MS) continue
          surviving.push(pt)
          if (elapsed < 0) continue

          const age = Math.min(1, elapsed / WAKE_LIFESPAN_MS)
          const life = Math.pow(1 - age, 1.5)
          const halfWidth = pt.radius * (1.05 + age * 0.55)
          const maxBound = halfWidth * 2.4

          activeWake.push({
            x: pt.x,
            y: pt.y,
            dirX: pt.dirX,
            dirY: pt.dirY,
            nx: pt.nx,
            ny: pt.ny,
            life,
            halfWidth,
            maxBound,
          })

          if (pt.x - maxBound < wakeMinX) wakeMinX = pt.x - maxBound
          if (pt.x + maxBound > wakeMaxX) wakeMaxX = pt.x + maxBound
          if (pt.y - maxBound < wakeMinY) wakeMinY = pt.y - maxBound
          if (pt.y + maxBound > wakeMaxY) wakeMaxY = pt.y + maxBound
        }
        wakePoints = surviving
      }

      const dxV = mouse.x - lastMouse.x
      const dyV = mouse.y - lastMouse.y
      const instantV = Math.sqrt(dxV * dxV + dyV * dyV)
      velocity += (instantV - velocity) * 0.12
      lastMouse.x = mouse.x
      lastMouse.y = mouse.y

      const speedFactor = Math.min(1, velocity / 36)
      const hoverRadius = 46
      const hoverRadiusSq = hoverRadius * hoverRadius
      const activeWakeCount = activeWake.length

      const minDim = Math.min(width, height)
      const maxDim = Math.max(width, height)

      // Diagonal Arrakis sunbeam geometry
      const beamOriginX = -width * 0.06
      const beamOriginY = -height * 0.08
      const beamDirX = 0.72
      const beamDirY = 0.694
      const beamNx = -beamDirY
      const beamNy = beamDirX
      const beamSway = Math.sin(t * 0.18) * minDim * 0.045
      const beamLenScale = maxDim * 1.18

      const dunePatches = [
        {
          x: width * (0.5 + 0.36 * Math.sin(t * 0.12 + 1.4)),
          y: height * (0.48 + 0.34 * Math.cos(t * 0.15 + 0.8)),
          r: minDim * 0.32,
          p: 0.14 * (0.5 + 0.5 * Math.sin(t * 0.34)),
        },
        {
          x: width * (0.24 + 0.26 * Math.sin(t * 0.19 + 3.6)),
          y: height * (0.72 + 0.22 * Math.cos(t * 0.21 + 2.4)),
          r: minDim * 0.26,
          p: 0.11 * (0.5 + 0.5 * Math.sin(t * 0.44 + 1.9)),
        },
      ]

      for (let i = 0; i < dots.length; i += 1) {
        const dot = dots[i]

        const d1 = asymmetricDuneWave(dot.primaryPhase - t * 0.045)
        const d2 = asymmetricDuneWave(dot.secondaryPhase + t * 0.025)
        let duneLight =
          (d1 * 0.68 + d2 * 0.32) * dot.regionMask + dot.microGrain * 0.26

        let x =
          dot.baseX +
          Math.sin(dot.primaryPhase * 6.283 - t * 0.7 + dot.seed * 0.5) * 1.15 +
          Math.sin(t * 0.8 + dot.seed) * 0.35
        let y =
          dot.baseY +
          Math.cos(dot.secondaryPhase * 6.283 + t * 0.5 + dot.seed * 0.5) * 0.75

        for (let j = 0; j < dunePatches.length; j += 1) {
          const dp = dunePatches[j]
          const dxP = dot.baseX - dp.x
          const dyP = dot.baseY - dp.y
          const distSqP = dxP * dxP + dyP * dyP
          if (distSqP < dp.r * dp.r) {
            const inf = 1 - Math.sqrt(distSqP) / dp.r
            duneLight += inf * inf * dp.p * 1.5
          }
        }

        const dxB = dot.baseX - beamOriginX
        const dyB = dot.baseY - beamOriginY
        const alongB = dxB * beamDirX + dyB * beamDirY
        let sunBeam = 0
        if (alongB > -80) {
          const acrossB = dxB * beamNx + dyB * beamNy + beamSway
          const beamHalfW = minDim * 0.21 + Math.max(0, alongB) * 0.2
          const latFade = Math.exp(-Math.pow(acrossB / beamHalfW, 2))
          if (latFade > 0.015) {
            const lenFade = Math.exp(-Math.max(0, alongB) / beamLenScale)
            const ribbon = 0.8 + 0.2 * Math.sin((acrossB / beamHalfW) * 4.2 + t * 0.25)
            sunBeam = latFade * lenFade * ribbon
          }
        }

        duneLight = Math.min(1, Math.max(0, duneLight + sunBeam * (0.2 + duneLight * 0.32)))

        const duneContrast = Math.pow(duneLight, 1.08)
        let r = sandTrough.r + (sandMid.r - sandTrough.r) * duneContrast
        let g = sandTrough.g + (sandMid.g - sandTrough.g) * duneContrast
        let b = sandTrough.b + (sandMid.b - sandTrough.b) * duneContrast

        const crestHighlight = Math.max(0, duneContrast - 0.5) / 0.5
        r += (sandCrest.r - r) * crestHighlight * 0.72
        g += (sandCrest.g - g) * crestHighlight * 0.72
        b += (sandCrest.b - b) * crestHighlight * 0.72

        let alpha = 0.14 + duneContrast * 0.42
        let size = (0.56 + duneContrast * 0.54) * dot.grainScale

        if (sunBeam > 0.02) {
          r += (sunTint.r - r) * sunBeam * 0.34
          g += (sunTint.g - g) * sunBeam * 0.34
          b += (sunTint.b - b) * sunBeam * 0.34
          alpha += sunBeam * (0.1 + duneContrast * 0.16)
          size += sunBeam * 0.22 * dot.grainScale
        }

        // Subtle cursor brush over distant sand when not dragging
        if (!isDragging) {
          const dxHover = dot.baseX - mouse.x
          const dyHover = dot.baseY - mouse.y
          const distSqHover = dxHover * dxHover + dyHover * dyHover
          if (distSqHover < hoverRadiusSq && distSqHover > 0.01) {
            const distHover = Math.sqrt(distSqHover)
            const h = 1 - distHover / hoverRadius
            const hSmooth = h * h * (0.55 + speedFactor * 0.45)
            x += (dxHover / distHover) * hSmooth * 3.2
            y += (dyHover / distHover) * hSmooth * 3.2
            alpha += hSmooth * 0.2
            size += hSmooth * 0.32
            r += (sandCrest.r - r) * hSmooth * 0.6
            g += (sandCrest.g - g) * hSmooth * 0.6
            b += (sandCrest.b - b) * hSmooth * 0.6
          }
        }

        // 0. Breach sinkhole
        if (breachHole && breachHole.strength > 0.01) {
          const dxH = dot.baseX - breachHole.x
          const dyH = dot.baseY - breachHole.y
          const maxHoleR = 68
          if (Math.abs(dxH) < maxHoleR && Math.abs(dyH) < maxHoleR) {
            const distH = Math.hypot(dxH, dyH)
            if (distH < maxHoleR) {
              const holeR = 26
              const sH = breachHole.strength
              if (distH < holeR) {
                const pit = Math.pow(1 - distH / holeR, 1.35) * sH
                const pull = pit * 5.0
                if (distH > 0.5) {
                  x -= (dxH / distH) * pull
                  y -= (dyH / distH) * pull
                }
                r += (wormDeepShadow.r - r) * pit * 0.92
                g += (wormDeepShadow.g - g) * pit * 0.92
                b += (wormDeepShadow.b - b) * pit * 0.92
                alpha *= 1 - pit * 0.72
                size *= 1 - pit * 0.28
              } else {
                const edgeH = (distH - holeR) / (maxHoleR - holeR)
                const rimEnv = Math.exp(-Math.pow(edgeH / 0.48, 1.5)) * sH
                const scatter = 0.4 + dot.rand2 * 1.1
                const tremor = Math.sin(t * 28 + dot.seed * 6) * rimEnv * 1.4
                x += ((dxH / distH) * 6.5 * scatter + WIND_X * 4.5) * rimEnv + tremor
                y += ((dyH / distH) * 6.5 * scatter + WIND_Y * 4.5) * rimEnv + tremor
                const lift = rimEnv * (0.35 + 0.65 * dot.rand1)
                r += (sandCrest.r - r) * lift * 0.45
                g += (sandCrest.g - g) * lift * 0.45
                b += (sandCrest.b - b) * lift * 0.45
                alpha += lift * 0.22
              }
            }
          }
        }

        // 1. Soft, feathery receding sand track behind the worm
        if (
          activeWakeCount > 0 &&
          dot.baseX >= wakeMinX &&
          dot.baseX <= wakeMaxX &&
          dot.baseY >= wakeMinY &&
          dot.baseY <= wakeMaxY
        ) {
          let wSum = 0
          let maxW = 0
          let accDispX = 0
          let accDispY = 0
          let accDust = 0
          let accTrench = 0

          for (let k = 0; k < activeWakeCount; k += 1) {
            const wk = activeWake[k]
            const dx = dot.baseX - wk.x
            const dy = dot.baseY - wk.y
            if (Math.abs(dx) > wk.maxBound || Math.abs(dy) > wk.maxBound) continue

            const along = dx * wk.dirX + dy * wk.dirY
            const across = dx * wk.nx + dy * wk.ny
            const longFalloff = Math.exp(-(along * along) / WAKE_LONG_SIGMA_SQ)
            const segW = longFalloff * wk.life
            if (segW < 0.02) continue

            const u = Math.abs(across) / wk.halfWidth
            if (u > 2.3) continue

            const dustMist = Math.exp(-Math.pow((u - 1.15) / 0.72, 2))
            const trench = u < 0.85 ? Math.pow(1 - u / 0.85, 1.8) : 0
            const scatter = 0.45 + dot.rand2 * 0.9
            const push = dustMist * 4.5 * scatter
            const smoothSign = Math.tanh(across / 8)

            wSum += segW
            if (segW > maxW) maxW = segW
            accDispX +=
              (wk.nx * smoothSign * push + WIND_X * dustMist * 3.5 * scatter) * segW
            accDispY +=
              (wk.ny * smoothSign * push + WIND_Y * dustMist * 3.5 * scatter) * segW
            accDust += dustMist * segW
            accTrench += trench * segW
          }

          if (wSum > 0.01) {
            const invW = 1 / wSum
            const env = Math.min(1, maxW * 1.1)
            const dustMist = accDust * invW * env
            const trench = accTrench * invW * env

            x += accDispX * invW * env
            y += accDispY * invW * env

            if (dustMist > 0.02) {
              const softHaze = dustMist * (0.45 + 0.55 * dot.rand1)
              r += (sandCrest.r - r) * softHaze * 0.35
              g += (sandCrest.g - g) * softHaze * 0.35
              b += (sandCrest.b - b) * softHaze * 0.35
              alpha += softHaze * 0.14
            }
            if (trench > 0.02) {
              const tAmt = Math.min(1, trench * 0.78)
              r += (trenchShadow.r - r) * tAmt
              g += (trenchShadow.g - g) * tAmt
              b += (trenchShadow.b - b) * tAmt
              alpha *= 1 - tAmt * 0.56
              size *= 1 - tAmt * 0.2
            }
          }
        }

        // 2. Distant 3D cylindrical Shai-Hulud + blowing sand edges
        if (
          capsuleCount > 0 &&
          dot.baseX >= bodyMinX &&
          dot.baseX <= bodyMaxX &&
          dot.baseY >= bodyMinY &&
          dot.baseY <= bodyMaxY
        ) {
          let bestU = Infinity
          let bestS = 0
          let bestSpineDist = 0
          let bestVis = 0
          let bestRx = 0
          let bestRy = 0
          let bestDist = 0
          let bestDirX = 1
          let bestDirY = 0
          let isAheadOfProw = false
          let prowFrontDist = 0
          let prowULat = 0
          let prowVis = 0

          for (let c = 0; c < capsuleCount; c += 1) {
            const cap = capsules[c]
            if (
              dot.baseX < cap.minX ||
              dot.baseX > cap.maxX ||
              dot.baseY < cap.minY ||
              dot.baseY > cap.maxY
            ) {
              continue
            }

            if (cap.k === 0) {
              const dx0 = dot.baseX - cap.ax
              const dy0 = dot.baseY - cap.ay
              const fwd = dx0 * cap.dirX + dy0 * cap.dirY
              if (fwd > 0) {
                const acrossSigned = dx0 * -cap.dirY + dy0 * cap.dirX
                const uLat = Math.abs(acrossSigned) / cap.rA
                const rimFwd = uLat < 1 ? Math.sqrt(1 - uLat * uLat) * 6 : 0
                if (fwd <= rimFwd && uLat < 1.0) {
                  if (uLat < bestU && cap.visA > 0.01) {
                    bestU = uLat
                    bestS = 0
                    bestSpineDist = rimFwd - fwd
                    bestVis = cap.visA
                    bestRx = -cap.dirY * acrossSigned
                    bestRy = cap.dirX * acrossSigned
                    bestDist = Math.abs(acrossSigned)
                    bestDirX = cap.dirX
                    bestDirY = cap.dirY
                    isAheadOfProw = false
                  }
                } else if (
                  fwd > rimFwd &&
                  fwd - rimFwd < 42 &&
                  uLat < 2.1 &&
                  cap.visA > 0.01
                ) {
                  isAheadOfProw = true
                  prowFrontDist = fwd - rimFwd
                  prowULat = uLat
                  prowVis = cap.visA
                  bestDirX = cap.dirX
                  bestDirY = cap.dirY
                  bestRx = -cap.dirY * acrossSigned
                  bestRy = cap.dirX * acrossSigned
                  bestDist = Math.abs(acrossSigned)
                }
                continue
              }
            }

            let projT = 0
            if (cap.invAbLenSq > 0) {
              projT =
                ((dot.baseX - cap.ax) * cap.abX + (dot.baseY - cap.ay) * cap.abY) *
                cap.invAbLenSq
              if (projT < 0) projT = 0
              else if (projT > 1) projT = 1
            }

            const cx = cap.ax + cap.abX * projT
            const cy = cap.ay + cap.abY * projT
            const rx = dot.baseX - cx
            const ry = dot.baseY - cy
            const distSq = rx * rx + ry * ry
            if (distSq > cap.maxRSq) continue

            const radius = cap.rA + cap.rDiff * projT
            const dist = Math.sqrt(distSq)
            const u = dist / radius
            if (u < bestU) {
              const vis = cap.visA + cap.visDiff * projT
              if (vis <= 0.01) continue
              bestU = u
              bestS = (cap.k + projT) / (BODY_SEGMENTS - 1)
              bestSpineDist = (cap.k + projT) * SEG_SPACING
              bestVis = vis
              bestRx = rx
              bestRy = ry
              bestDist = dist
              bestDirX = cap.dirX
              bestDirY = cap.dirY
              isAheadOfProw = false
            }
          }

          if (bestU < 3.3 && bestVis > 0.01) {
            const nxOut = bestDist > 0.01 ? bestRx / bestDist : 0
            const nyOut = bestDist > 0.01 ? bestRy / bestDist : 0

            if (bestU < 1.0) {
              const nz = Math.sqrt(Math.max(0, 1 - bestU * bestU))
              const nrmX = nxOut * bestU
              const nrmY = nyOut * bestU
              const ndotl = Math.max(0, nrmX * SUN_X + nrmY * SUN_Y + nz * SUN_Z)

              const ringCurve = nz * 8.5
              const peristalsis = Math.sin(t * 4.2 - bestS * 11) * 1.1
              const plateH = plateHeightProfile(bestSpineDist - ringCurve + peristalsis)

              const spec = Math.pow(ndotl, 3.2) * 0.35
              const shade = Math.min(1, (0.14 + ndotl * 0.86) * plateH + spec * plateH)

              x += (-bestDirX * (plateH - 0.65) * 1.6 - nz * 1.8) * bestVis
              y += (-bestDirY * (plateH - 0.65) * 1.6 - nz * 2.2) * bestVis

              let finalR: number
              let finalG: number
              let finalB: number
              if (shade < 0.34) {
                const m = shade / 0.34
                finalR = wormDeepShadow.r + (wormShadow.r - wormDeepShadow.r) * m
                finalG = wormDeepShadow.g + (wormShadow.g - wormDeepShadow.g) * m
                finalB = wormDeepShadow.b + (wormShadow.b - wormDeepShadow.b) * m
              } else if (shade < 0.72) {
                const m = (shade - 0.34) / 0.38
                finalR = wormShadow.r + (wormOchre.r - wormShadow.r) * m
                finalG = wormShadow.g + (wormOchre.g - wormShadow.g) * m
                finalB = wormShadow.b + (wormOchre.b - wormShadow.b) * m
              } else {
                const m = (shade - 0.72) / 0.28
                finalR = wormOchre.r + (wormHighlight.r - wormOchre.r) * m
                finalG = wormOchre.g + (wormHighlight.g - wormOchre.g) * m
                finalB = wormOchre.b + (wormHighlight.b - wormOchre.b) * m
              }

              const edgeSoft = bestU > 0.88 ? 1 - (bestU - 0.88) / 0.12 : 1
              const blend = bestVis * (0.55 + 0.45 * edgeSoft)

              r += (finalR - r) * blend
              g += (finalG - g) * blend
              b += (finalB - b) * blend

              const targetAlpha = 0.22 + shade * 0.72
              alpha += (targetAlpha - alpha) * blend

              const targetSize = (0.58 + shade * 0.95) * dot.grainScale
              size += (targetSize - size) * blend
            } else {
              const edgeDist = bestU - 1.0
              const awayFromSun = Math.max(0, -(nxOut * SUN_X + nyOut * SUN_Y))
              const castShadow =
                awayFromSun * Math.exp(-Math.pow(edgeDist / 0.55, 2)) * bestVis
              if (castShadow > 0.02) {
                r *= 1 - castShadow * 0.52
                g *= 1 - castShadow * 0.52
                b *= 1 - castShadow * 0.52
                alpha *= 1 - castShadow * 0.38
              }

              const blowEnv = Math.exp(-Math.pow(edgeDist / 1.15, 1.45)) * bestVis
              if (blowEnv > 0.015) {
                const gustWave =
                  0.55 + 0.45 * Math.sin(t * 7.2 + dot.seed * 5.0 - edgeDist * 3.4)
                const scatter = (0.35 + dot.rand2 * 1.15) * gustWave
                const sideBlow = blowEnv * 11.5 * scatter
                const windDrift = blowEnv * 9.0 * (0.4 + dot.rand1 * 0.9)
                const trailShear = blowEnv * 5.5 * scatter

                x += nxOut * sideBlow - bestDirX * trailShear + WIND_X * windDrift
                y += nyOut * sideBlow - bestDirY * trailShear + WIND_Y * windDrift

                const mistLift =
                  blowEnv * (0.28 + 0.72 * dot.rand1) * (1 - castShadow * 0.5)
                r += (sandCrest.r - r) * mistLift * 0.55
                g += (sandCrest.g - g) * mistLift * 0.55
                b += (sandCrest.b - b) * mistLift * 0.55
                alpha += mistLift * 0.24
                size += mistLift * 0.32 * dot.grainScale
              }
            }
          } else if (isAheadOfProw && prowVis > 0.01) {
            const fwdEnv =
              Math.exp(-Math.pow(prowFrontDist / 24, 1.5)) *
              Math.exp(-Math.pow(prowULat / 1.25, 2)) *
              prowVis
            if (fwdEnv > 0.015) {
              const nxLat = bestDist > 0.01 ? bestRx / bestDist : 0
              const nyLat = bestDist > 0.01 ? bestRy / bestDist : 0
              const scatter = 0.4 + dot.rand2 * 1.1
              const flutter = 0.65 + 0.35 * Math.sin(t * 8.5 + dot.seed * 6)
              x += (bestDirX * 10 + nxLat * 8 + WIND_X * 6) * fwdEnv * scatter * flutter
              y += (bestDirY * 10 + nyLat * 8 + WIND_Y * 6) * fwdEnv * scatter * flutter
              const lift = fwdEnv * (0.35 + 0.65 * dot.rand1)
              r += (sandCrest.r - r) * lift * 0.55
              g += (sandCrest.g - g) * lift * 0.55
              b += (sandCrest.b - b) * lift * 0.55
              alpha += lift * 0.26
              size += lift * 0.35 * dot.grainScale
            }
          }
        }

        // 3. Vertical Dune swallow
        if (activeSwallowCount > 0) {
          for (let sIdx = 0; sIdx < activeSwallowCount; sIdx += 1) {
            const sw = activeSwallows[sIdx]
            const dxS = dot.baseX - sw.x
            const dyS = dot.baseY - sw.y
            if (Math.abs(dxS) > sw.maxBound || Math.abs(dyS) > sw.maxBound) continue

            const distSqS = dxS * dxS + dyS * dyS
            if (distSqS > sw.maxBoundSq) continue

            const distS = Math.sqrt(distSqS)
            const nxS = distS > 0.01 ? dxS / distS : 0
            const nyS = distS > 0.01 ? dyS / distS : 0

            if (sw.funnel > 0.01 && distS < 88) {
              const fEnv = Math.exp(-Math.pow(distS / 48, 1.7)) * sw.funnel
              const pull = fEnv * 11.5 * (0.55 + 0.45 * dot.rand2)
              const tremor = Math.sin(t * 40 + dot.seed * 7) * fEnv * 2.0
              x -= nxS * pull - tremor
              y -= nyS * pull - tremor
              if (distS < 34) {
                const sinkDark = Math.pow(1 - distS / 34, 1.4) * sw.funnel
                r += (wormDeepShadow.r - r) * sinkDark * 0.85
                g += (wormDeepShadow.g - g) * sinkDark * 0.85
                b += (wormDeepShadow.b - b) * sinkDark * 0.85
                alpha *= 1 - sinkDark * 0.6
              }
            }

            if (sw.mawVis > 0.01 && sw.mawR > 1) {
              const uM = distS / sw.mawR
              if (uM < 0.7) {
                const angle = Math.atan2(dyS, dxS)
                const teethRaw = 0.5 + 0.5 * Math.sin(angle * 22 + sw.prog * 2.5)
                const teeth = Math.pow(teethRaw, 2.1)
                const innerBand = Math.max(0, (uM - 0.16) / 0.54)
                const toothVis = teeth * innerBand * innerBand * sw.mawVis

                const gulpPull = (4.5 + sw.gulpSuction * 10.0) * (1 - uM) * sw.mawVis
                x -= nxS * gulpPull
                y -= nyS * gulpPull

                const voidDark = Math.pow(1 - uM / 0.7, 0.85) * sw.mawVis
                const baseR = wormDeepShadow.r * 0.42
                const baseG = wormDeepShadow.g * 0.42
                const baseB = wormDeepShadow.b * 0.42
                r += (baseR - r) * voidDark + (wormHighlight.r - baseR) * toothVis * 0.78
                g += (baseG - g) * voidDark + (wormHighlight.g - baseG) * toothVis * 0.78
                b += (baseB - b) * voidDark + (wormHighlight.b - baseB) * toothVis * 0.78

                const targetAlpha = 0.06 + toothVis * 0.74
                alpha += (targetAlpha - alpha) * sw.mawVis
                const targetSize = (0.42 + toothVis * 0.95) * dot.grainScale
                size += (targetSize - size) * sw.mawVis
              } else if (uM <= 1.06) {
                const rimPos = (uM - 0.7) / 0.36
                const rimArch = Math.sin(rimPos * Math.PI)
                const rimSlope = (rimPos - 0.5) * 2
                const ndotl = Math.max(
                  0,
                  nxS * rimSlope * SUN_X + nyS * rimSlope * SUN_Y + rimArch * SUN_Z,
                )

                const angle = Math.atan2(dyS, dxS)
                const ridgeTex = 0.72 + 0.28 * Math.sin(angle * 22)
                const shade = Math.min(
                  1,
                  (0.18 + ndotl * 0.85) * ridgeTex + Math.pow(ndotl, 3) * 0.25,
                )

                const lipShift = (3.5 - sw.gulpSuction * 7.5) * rimArch * sw.mawVis
                x += nxS * lipShift - rimArch * 1.6 * sw.mawVis
                y += nyS * lipShift - rimArch * 2.0 * sw.mawVis

                let lipR: number
                let lipG: number
                let lipB: number
                if (shade < 0.45) {
                  const m = shade / 0.45
                  lipR = wormShadow.r + (wormOchre.r - wormShadow.r) * m
                  lipG = wormShadow.g + (wormOchre.g - wormShadow.g) * m
                  lipB = wormShadow.b + (wormOchre.b - wormShadow.b) * m
                } else {
                  const m = (shade - 0.45) / 0.55
                  lipR = wormOchre.r + (wormHighlight.r - wormOchre.r) * m
                  lipG = wormOchre.g + (wormHighlight.g - wormOchre.g) * m
                  lipB = wormOchre.b + (wormHighlight.b - wormOchre.b) * m
                }

                const lipBlend = sw.mawVis * (0.45 + 0.55 * rimArch)
                r += (lipR - r) * lipBlend
                g += (lipG - g) * lipBlend
                b += (lipB - b) * lipBlend
                alpha += (0.26 + shade * 0.7 - alpha) * lipBlend
                size += ((0.65 + shade * 0.98) * dot.grainScale - size) * lipBlend
              } else if (uM < 2.75) {
                const edgeD = uM - 1.06
                const awayFromSun = Math.max(0, -(nxS * SUN_X + nyS * SUN_Y))
                const castSh =
                  awayFromSun * Math.exp(-Math.pow(edgeD / 0.52, 2)) * sw.mawVis
                if (castSh > 0.02) {
                  r *= 1 - castSh * 0.5
                  g *= 1 - castSh * 0.5
                  b *= 1 - castSh * 0.5
                  alpha *= 1 - castSh * 0.35
                }

                const env = Math.exp(-Math.pow(edgeD / 0.92, 1.45)) * sw.mawVis
                if (env > 0.015) {
                  const scatter = 0.4 + dot.rand2 * 1.1
                  const radialPush = (1 - sw.gulpSuction * 1.75) * 11.0 * env * scatter
                  const tremor = Math.sin(t * 34 + dot.seed * 6) * env * 1.6
                  x += nxS * radialPush + WIND_X * env * 8.0 * dot.rand1 + tremor
                  y += nyS * radialPush + WIND_Y * env * 8.0 * dot.rand1 + tremor

                  const lift = env * (0.25 + 0.75 * dot.rand1) * (1 - castSh * 0.5)
                  r += (sandCrest.r - r) * lift * 0.52
                  g += (sandCrest.g - g) * lift * 0.52
                  b += (sandCrest.b - b) * lift * 0.52
                  alpha += lift * 0.24
                  size += lift * 0.3 * dot.grainScale
                }
              }
            }

            if (sw.crater > 0.01 && distS < 64) {
              const cEnv = Math.exp(-Math.pow(distS / 32, 1.8)) * sw.crater
              const slump = cEnv * 7.0
              x -= nxS * slump
              y -= nyS * slump
              r += (trenchShadow.r - r) * cEnv * 0.8
              g += (trenchShadow.g - g) * cEnv * 0.8
              b += (trenchShadow.b - b) * cEnv * 0.8
              alpha *= 1 - cEnv * 0.55
              size *= 1 - cEnv * 0.22
            }
          }
        }

        if (alpha > 0.025) {
          context.fillStyle = `rgba(${Math.round(r)}, ${Math.round(g)}, ${Math.round(b)}, ${Math.min(0.95, alpha)})`
          context.beginPath()
          context.arc(x, y, Math.max(0.22, size), 0, Math.PI * 2)
          context.fill()
        }
      }

      // Fine windblown sand dust wisps
      if (dustParticles.length > 0) {
        const nextDust: DustParticle[] = []
        for (let i = 0; i < dustParticles.length; i += 1) {
          const p = dustParticles[i]
          p.life += dt
          if (p.life >= p.maxLife) continue
          p.x += p.vx * dt
          p.y += p.vy * dt
          p.vx = p.vx * 0.96 + WIND_X * 1.2
          p.vy = p.vy * 0.96 + WIND_Y * 1.2
          const prog = p.life / p.maxLife
          const dustAlpha = Math.sin(prog * Math.PI) * palette.dustAlpha
          context.fillStyle = `rgba(${sandCrest.r}, ${sandCrest.g}, ${sandCrest.b}, ${dustAlpha})`
          context.beginPath()
          context.arc(p.x, p.y, p.size * (1 - prog * 0.3), 0, Math.PI * 2)
          context.fill()
          nextDust.push(p)
        }
        dustParticles = nextDust
      }

      // Subtle atmospheric volumetric sunbeam shafts from upper-left
      context.save()
      context.globalCompositeOperation = palette.beamComposite

      const bloomR = maxDim * 0.72
      const bloom = context.createRadialGradient(
        beamOriginX,
        beamOriginY,
        0,
        beamOriginX,
        beamOriginY,
        bloomR,
      )
      const bloomPulse = (0.085 + 0.015 * Math.sin(t * 0.32)) * palette.beamAlphaScale
      bloom.addColorStop(0, `rgba(${palette.beamBloomInner}, ${bloomPulse})`)
      bloom.addColorStop(0.38, `rgba(${palette.beamBloomMid}, ${bloomPulse * 0.42})`)
      bloom.addColorStop(1, palette.beamBloomOuter)
      context.fillStyle = bloom
      context.fillRect(0, 0, width, height)

      const beamAngle = Math.atan2(beamDirY, beamDirX)
      const beamLength = Math.hypot(width, height) * 1.25
      const shafts = [
        {
          offset: -minDim * 0.14 - beamSway * 0.8,
          halfW: minDim * 0.28,
          alpha: (0.042 + 0.008 * Math.sin(t * 0.27)) * palette.beamAlphaScale,
        },
        {
          offset: -beamSway,
          halfW: minDim * 0.19,
          alpha: (0.052 + 0.01 * Math.sin(t * 0.35 + 1.4)) * palette.beamAlphaScale,
        },
        {
          offset: minDim * 0.16 - beamSway * 1.1,
          halfW: minDim * 0.23,
          alpha: (0.032 + 0.007 * Math.sin(t * 0.22 + 2.8)) * palette.beamAlphaScale,
        },
      ]

      context.translate(beamOriginX, beamOriginY)
      context.rotate(beamAngle)

      const sliceCount = 24
      const sliceLen = beamLength / sliceCount
      for (let s = 0; s < shafts.length; s += 1) {
        const sh = shafts[s]
        for (let k = 0; k < sliceCount; k += 1) {
          const x0 = k * sliceLen
          const x1 = x0 + sliceLen + 1
          const u0 = (k + 0.5) / sliceCount
          const longFade = Math.pow(1 - u0, 1.45)
          const spread = 0.55 + u0 * 1.15
          const hw = sh.halfW * spread
          const a = sh.alpha * longFade
          if (a < 0.002) continue

          const latGrad = context.createLinearGradient(
            0,
            sh.offset - hw,
            0,
            sh.offset + hw,
          )
          latGrad.addColorStop(0, palette.beamShaftEdge)
          latGrad.addColorStop(0.28, `rgba(${palette.beamShaftMid}, ${a * 0.35})`)
          latGrad.addColorStop(0.5, `rgba(${palette.beamShaftCenter}, ${a})`)
          latGrad.addColorStop(0.72, `rgba(${palette.beamShaftMid}, ${a * 0.35})`)
          latGrad.addColorStop(1, palette.beamShaftEdge)

          context.fillStyle = latGrad
          context.fillRect(x0, sh.offset - hw, x1 - x0, hw * 2)
        }
      }

      context.restore()
    }

    function animate(timeMs: number) {
      animationFrameId = window.requestAnimationFrame(animate)
      if (document.hidden) return
      drawFrame(timeMs)
    }

    function start() {
      if (animationFrameId !== null) {
        window.cancelAnimationFrame(animationFrameId)
        animationFrameId = null
      }
      lastFrameTime = 0
      if (isReducedMotion()) {
        drawFrame(0)
      } else {
        animationFrameId = window.requestAnimationFrame(animate)
      }
    }

    redrawStaticRef.current = () => {
      if (isReducedMotion()) {
        drawFrame(0)
      }
    }

    const handlePointerDown = (e: PointerEvent) => {
      if (e.pointerType === 'mouse' && e.button !== 0) return
      const target = e.target instanceof Element ? e.target : null
      if (target?.closest(INTERACTIVE_SELECTOR)) return

      mouse.x = e.clientX
      mouse.y = e.clientY
      isDragging = true
      document.body.classList.add('worm-dragging')
      spawnWormAt(e.clientX, e.clientY)
    }

    const handlePointerMove = (e: PointerEvent) => {
      mouse.x = e.clientX
      mouse.y = e.clientY
    }

    const handleVisibilityChange = () => {
      if (document.hidden) stopDragging()
    }

    const handleMouseLeave = () => {
      mouse.x = -1000
      mouse.y = -1000
    }

    const handleResize = () => {
      initDots()
      if (isReducedMotion()) {
        drawFrame(0)
      }
    }

    window.addEventListener('pointerdown', handlePointerDown)
    window.addEventListener('pointermove', handlePointerMove)
    window.addEventListener('pointerup', stopDragging)
    window.addEventListener('pointercancel', stopDragging)
    window.addEventListener('blur', stopDragging)
    window.addEventListener('resize', handleResize)
    document.addEventListener('visibilitychange', handleVisibilityChange)
    document.addEventListener('mouseleave', handleMouseLeave)
    prefersReducedMotion?.addEventListener('change', start)

    initDots()
    start()

    return () => {
      redrawStaticRef.current = null
      if (animationFrameId !== null) {
        window.cancelAnimationFrame(animationFrameId)
      }
      document.body.classList.remove('worm-dragging')
      window.removeEventListener('pointerdown', handlePointerDown)
      window.removeEventListener('pointermove', handlePointerMove)
      window.removeEventListener('pointerup', stopDragging)
      window.removeEventListener('pointercancel', stopDragging)
      window.removeEventListener('blur', stopDragging)
      window.removeEventListener('resize', handleResize)
      document.removeEventListener('visibilitychange', handleVisibilityChange)
      document.removeEventListener('mouseleave', handleMouseLeave)
      prefersReducedMotion?.removeEventListener('change', start)
    }
  }, [])

  return <canvas ref={canvasRef} className="background-dots" aria-hidden="true" />
}
