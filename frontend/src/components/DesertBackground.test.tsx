import { fireEvent, render } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DesertBackground } from './DesertBackground'

function createMockContext2D() {
  const gradient = { addColorStop: vi.fn() }
  return {
    setTransform: vi.fn(),
    clearRect: vi.fn(),
    beginPath: vi.fn(),
    arc: vi.fn(),
    fill: vi.fn(),
    fillRect: vi.fn(),
    save: vi.fn(),
    restore: vi.fn(),
    translate: vi.fn(),
    rotate: vi.fn(),
    createRadialGradient: vi.fn(() => gradient),
    createLinearGradient: vi.fn(() => gradient),
    fillStyle: '',
    globalCompositeOperation: 'source-over',
  } as unknown as CanvasRenderingContext2D
}

describe('DesertBackground', () => {
  let mockCtx: CanvasRenderingContext2D
  const origInnerWidth = window.innerWidth
  const origInnerHeight = window.innerHeight

  beforeEach(() => {
    mockCtx = createMockContext2D()
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(mockCtx)
    Object.defineProperty(window, 'innerWidth', { configurable: true, value: 320 })
    Object.defineProperty(window, 'innerHeight', { configurable: true, value: 240 })
  })

  afterEach(() => {
    vi.restoreAllMocks()
    document.body.classList.remove('worm-dragging')
    Object.defineProperty(window, 'innerWidth', { configurable: true, value: origInnerWidth })
    Object.defineProperty(window, 'innerHeight', { configurable: true, value: origInnerHeight })
  })

  it('renders a decorative fixed canvas, animates frames, and cleans up on unmount', () => {
    const rafSpy = vi.spyOn(window, 'requestAnimationFrame').mockReturnValue(42)
    const cancelSpy = vi.spyOn(window, 'cancelAnimationFrame').mockImplementation(() => {})

    const { container, unmount } = render(<DesertBackground theme="dark" />)
    const canvas = container.querySelector('canvas.background-dots')

    expect(canvas).toBeInTheDocument()
    expect(canvas).toHaveAttribute('aria-hidden', 'true')
    expect(rafSpy).toHaveBeenCalledTimes(1)

    // Invoke scheduled animation frame
    const frameCallback = rafSpy.mock.calls[0][0]
    frameCallback(16)
    expect(mockCtx.clearRect).toHaveBeenCalled()
    expect(mockCtx.arc).toHaveBeenCalled()

    unmount()
    expect(cancelSpy).toHaveBeenCalledWith(42)
  })

  it('draws a static frame without rAF when prefers-reduced-motion is enabled and redraws on theme change', () => {
    const rafSpy = vi.spyOn(window, 'requestAnimationFrame')
    const matchMediaSpy = vi.spyOn(window, 'matchMedia').mockReturnValue({
      matches: true,
      media: '(prefers-reduced-motion: reduce)',
      onchange: null,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      addListener: vi.fn(),
      removeListener: vi.fn(),
      dispatchEvent: vi.fn(),
    } as unknown as MediaQueryList)

    const { rerender } = render(<DesertBackground theme="dark" />)
    expect(rafSpy).not.toHaveBeenCalled()
    expect(mockCtx.clearRect).toHaveBeenCalledTimes(1)
    expect(mockCtx.globalCompositeOperation).toBe('screen')

    rerender(<DesertBackground theme="light" />)
    expect(mockCtx.clearRect).toHaveBeenCalledTimes(2)
    expect(mockCtx.globalCompositeOperation).toBe('source-over')

    matchMediaSpy.mockRestore()
  })

  it('activates worm dragging on backdrop pointerdown and ignores clicks inside panels or buttons', () => {
    vi.spyOn(window, 'requestAnimationFrame').mockReturnValue(1)
    vi.spyOn(window, 'cancelAnimationFrame').mockImplementation(() => {})

    const { getByRole, container } = render(
      <div>
        <DesertBackground theme="dark" />
        <section className="panel">
          <button type="button">Action</button>
        </section>
      </div>,
    )

    // Clicking a button or panel should NOT trigger worm dragging
    fireEvent.pointerDown(getByRole('button', { name: 'Action' }), { button: 0, pointerType: 'mouse' })
    expect(document.body).not.toHaveClass('worm-dragging')

    const panel = container.querySelector('.panel')!
    fireEvent.pointerDown(panel, { button: 0, pointerType: 'mouse' })
    expect(document.body).not.toHaveClass('worm-dragging')

    // Pressing on the backdrop SHOULD activate worm dragging and clear on pointerup
    fireEvent.pointerDown(document.body, {
      button: 0,
      pointerType: 'mouse',
      clientX: 40,
      clientY: 40,
    })
    expect(document.body).toHaveClass('worm-dragging')

    fireEvent.pointerUp(window, { clientX: 80, clientY: 60 })
    expect(document.body).not.toHaveClass('worm-dragging')
  })
})
