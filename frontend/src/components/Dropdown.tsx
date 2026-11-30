import { type ReactNode, useCallback, useEffect, useId, useRef, useState } from 'react'

interface DropdownProps {
  label: string
  icon: ReactNode
  text?: string
  badge?: number
  align?: 'start' | 'end'
  panelClassName?: string
  children: (close: () => void) => ReactNode
}

export function Dropdown({
  label,
  icon,
  text,
  badge,
  align = 'end',
  panelClassName = '',
  children,
}: DropdownProps) {
  const [open, setOpen] = useState(false)
  const rootRef = useRef<HTMLDivElement | null>(null)
  const panelId = useId()
  const close = useCallback(() => setOpen(false), [])

  useEffect(() => {
    if (!open) return
    const handlePointerDown = (event: PointerEvent) => {
      if (!rootRef.current?.contains(event.target as Node)) setOpen(false)
    }
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setOpen(false)
    }
    document.addEventListener('pointerdown', handlePointerDown)
    document.addEventListener('keydown', handleKeyDown)
    return () => {
      document.removeEventListener('pointerdown', handlePointerDown)
      document.removeEventListener('keydown', handleKeyDown)
    }
  }, [open])

  return (
    <div className="dropdown" ref={rootRef}>
      <button
        type="button"
        className={`header-btn ${open ? 'header-btn--open' : ''} ${text ? '' : 'header-btn--icon'}`}
        aria-label={label}
        aria-haspopup="true"
        aria-expanded={open}
        aria-controls={open ? panelId : undefined}
        onClick={() => setOpen((prev) => !prev)}
      >
        {icon}
        {text ? <span>{text}</span> : null}
        {badge ? <span className="header-btn__badge">{badge}</span> : null}
      </button>
      {open ? (
        <div id={panelId} className={`dropdown__panel dropdown__panel--${align} ${panelClassName}`}>
          {children(close)}
        </div>
      ) : null}
    </div>
  )
}
