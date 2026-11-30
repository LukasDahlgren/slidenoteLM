import { useState } from 'react'
import type { JobStatusResponse } from '../types'

interface JobCardProps {
  token: string
  job: JobStatusResponse | null
  isLoading: boolean
  pollError: string | null
  canFollowActive: boolean
  totalQueued: number
  isActionBusy: boolean
  onFollowActive: () => void
  onCancel: (token: string) => void
  onRetry: (token: string) => void
  onClose: () => void
}

const STATUS_LABELS: Record<JobStatusResponse['status'], string> = {
  queued: 'Queued',
  processing: 'Processing',
  completed: 'Completed',
  failed: 'Failed',
  cancelled: 'Cancelled',
}

function describeProgress(job: JobStatusResponse, totalQueued: number): string {
  if (job.status === 'queued') {
    const position = job.queue_index ?? 1
    return totalQueued > 0 ? `Queued #${position} of ${totalQueued}` : `Queued #${position}`
  }
  const running = job.stages.find((stage) => stage.status === 'running')
  const message = running?.message?.trim()
  return message ? `${job.current_stage_label} · ${message}` : job.current_stage_label
}

export function JobCard({
  token,
  job,
  isLoading,
  pollError,
  canFollowActive,
  totalQueued,
  isActionBusy,
  onFollowActive,
  onCancel,
  onRetry,
  onClose,
}: JobCardProps) {
  const [copied, setCopied] = useState(false)

  const sharePath = job?.result_url ?? `/jobs/${token}`
  const isPreparing = job?.pipeline_role === 'preparing'
  const isRunning = job?.status === 'queued' || job?.status === 'processing'
  const canCancel = Boolean(job) && isRunning && job?.can_cancel !== false
  const canRetry =
    (job?.status === 'failed' || job?.status === 'cancelled') && Boolean(job?.can_retry)

  const handleCopyLink = async () => {
    try {
      await navigator.clipboard.writeText(`${window.location.origin}${sharePath}`)
      setCopied(true)
      window.setTimeout(() => setCopied(false), 1800)
    } catch {
      setCopied(false)
    }
  }

  return (
    <section className="panel job-card" aria-label="Job progress">
      <div className="job-card__header">
        <div className="job-card__titles">
          <h2 className="job-card__title">
            {job ? job.queue_label || job.slides_filename : isLoading ? 'Loading…' : 'Job'}
          </h2>
          {job ? <p className="job-card__subtitle">{job.recording_filename}</p> : null}
        </div>
        <div className="job-card__header-actions">
          {job ? (
            <span
              className={`status-badge ${
                isPreparing ? 'status-badge--preparing' : `status-badge--${job.status}`
              }`}
            >
              {isPreparing ? 'Preparing' : STATUS_LABELS[job.status]}
            </span>
          ) : null}
          <button
            type="button"
            className="btn btn--ghost btn--sm icon-btn"
            aria-label="Close"
            onClick={onClose}
          >
            ×
          </button>
        </div>
      </div>

      {job && isRunning ? (
        <div className="job-card__progress">
          <div className="progress-track" aria-hidden="true">
            <div
              className={`progress-track__fill ${isPreparing ? 'progress-track__fill--preparing' : ''}`}
              style={{ width: `${job.progress_pct}%` }}
            />
          </div>
          <div className="job-card__stage">
            <span>{describeProgress(job, totalQueued)}</span>
            <span className="job-card__pct">{job.progress_pct}%</span>
          </div>
          {job.waiting_reason ? (
            <p className="job-card__waiting">{job.waiting_reason}</p>
          ) : null}
        </div>
      ) : null}

      {pollError ? (
        <div className="alert alert--error" role="alert">
          {pollError}
        </div>
      ) : null}

      {job?.error ? (
        <div className="alert alert--error" role="alert">
          <strong>Failed at {job.error.stage_label}</strong>
          <p>{job.error.message}</p>
          <p className="alert__hint">{job.error.hint}</p>
        </div>
      ) : null}

      {job?.download_ready && job.download_url ? (
        <div className="download-bar">
          <span className="download-bar__filename">{job.download_filename}</span>
          <a
            href={job.download_url}
            download={job.download_filename ?? undefined}
            className="btn btn--primary btn--sm"
          >
            Download .md
          </a>
        </div>
      ) : null}

      <div className="job-card__actions">
        {canFollowActive ? (
          <button type="button" className="btn btn--ghost btn--sm" onClick={onFollowActive}>
            Follow active job
          </button>
        ) : null}
        {canRetry ? (
          <button
            type="button"
            className="btn btn--primary btn--sm"
            disabled={isActionBusy}
            onClick={() => onRetry(token)}
          >
            Retry
          </button>
        ) : null}
        {canCancel ? (
          <button
            type="button"
            className="btn btn--ghost btn--sm"
            disabled={isActionBusy}
            onClick={() => onCancel(token)}
          >
            Cancel
          </button>
        ) : null}
        <button
          type="button"
          className="btn btn--ghost btn--sm"
          onClick={() => void handleCopyLink()}
          title={sharePath}
        >
          {copied ? 'Link copied' : 'Copy link'}
        </button>
      </div>
    </section>
  )
}
