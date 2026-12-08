import { getDownloadUrl } from '../api'
import { formatTimestamp } from '../constants'
import type { HistoryEntry } from '../types'

interface CompletedPanelProps {
  entries: HistoryEntry[]
  selectedToken: string | null
  onSelect: (token: string) => void
}

export function CompletedPanel({ entries, selectedToken, onSelect }: CompletedPanelProps) {
  const completed = entries.filter(
    (entry) => entry.status === 'completed' && entry.downloadReady,
  )

  if (completed.length === 0) return null

  return (
    <section className="panel queue-panel" aria-label="Finished jobs">
      <div className="queue-panel__header">
        <div>
          <h2 className="panel__title">Finished</h2>
          <p className="queue-panel__summary">
            {completed.length} {completed.length === 1 ? 'lecture' : 'lectures'} ready to
            download
          </p>
        </div>
      </div>

      <ul className="queue-list">
        {completed.map((entry) => {
          const isSelected = entry.token === selectedToken
          const title = entry.queueLabel || entry.slidesFilename
          const href = entry.downloadUrl ?? getDownloadUrl(entry.token)

          return (
            <li
              key={entry.token}
              className={`queue-item ${isSelected ? 'queue-item--selected' : ''}`}
            >
              <button
                type="button"
                className="queue-item__select"
                aria-current={isSelected ? 'true' : undefined}
                onClick={() => onSelect(entry.token)}
              >
                <div className="queue-item__top">
                  <span className="status-badge status-badge--completed">DONE</span>
                  <span className="queue-item__title" title={title}>
                    {title}
                  </span>
                </div>
                <div className="queue-item__meta-row">
                  <span className="queue-item__subtitle" title={entry.recordingFilename}>
                    {entry.recordingFilename}
                  </span>
                  <span className="divider-dot" aria-hidden="true">
                    ·
                  </span>
                  <span className="queue-item__stage">{formatTimestamp(entry.updatedAt)}</span>
                </div>
              </button>

              <div className="queue-item__actions">
                <a
                  href={href}
                  download={entry.downloadFilename ?? undefined}
                  className="btn btn--primary btn--sm"
                  aria-label={`Download notes for ${title}`}
                >
                  Download .md
                </a>
              </div>
            </li>
          )
        })}
      </ul>
    </section>
  )
}
