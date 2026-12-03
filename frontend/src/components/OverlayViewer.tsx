import { useEffect, useState } from 'react'
import { ArrowLeft, Eye, EyeOff, Loader2 } from 'lucide-react'
import { generateOverlay } from '../services/api'

interface OverlayViewerProps {
  evaluationId: string
  originalImageUrl: string
  onBack: () => void
}

export default function OverlayViewer({
  evaluationId,
  originalImageUrl,
  onBack,
}: OverlayViewerProps) {
  const [showSkeleton, setShowSkeleton] = useState(true)
  const [showOutline, setShowOutline] = useState(true)
  const [opacity, setOpacity] = useState(0.8)
  const [overlayUrl, setOverlayUrl] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    let active = true
    const loadOverlay = async () => {
      setLoading(true)
      try {
        const url = await generateOverlay(
          evaluationId,
          showSkeleton,
          showOutline ? opacity : 0.0
        )
        if (active) setOverlayUrl(url)
      } catch {
        if (active) setOverlayUrl(originalImageUrl)
      } finally {
        if (active) setLoading(false)
      }
    }
    loadOverlay()
    return () => {
      active = false
    }
  }, [evaluationId, showSkeleton, showOutline, opacity, originalImageUrl])

  return (
    <div className="space-y-5 rounded-2xl border border-purple-500/40 bg-pose-card p-6">
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-pose-border pb-4">
        <div className="flex items-center gap-3">
          <button
            type="button"
            onClick={onBack}
            className="flex items-center gap-2 rounded-xl border border-pose-border bg-white/5 px-3.5 py-2 text-sm font-medium text-slate-200 hover:bg-white/10"
          >
            <ArrowLeft className="h-4 w-4" />
            Back to Side-by-Side
          </button>
          <div>
            <h2 className="text-lg font-semibold text-white">Overlay Comparison</h2>
            <p className="text-xs text-slate-400">
              Compare your original pose against the aligned recommended outline
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <button
            type="button"
            onClick={() => setShowSkeleton((v) => !v)}
            className={`flex items-center gap-2 rounded-xl border px-3.5 py-2 text-xs font-medium transition ${
              showSkeleton
                ? 'border-purple-500/50 bg-purple-600/20 text-purple-200'
                : 'border-pose-border bg-white/5 text-slate-400'
            }`}
          >
            {showSkeleton ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
            Original Skeleton
          </button>

          <button
            type="button"
            onClick={() => setShowOutline((v) => !v)}
            className={`flex items-center gap-2 rounded-xl border px-3.5 py-2 text-xs font-medium transition ${
              showOutline
                ? 'border-purple-500/50 bg-purple-600/20 text-purple-200'
                : 'border-pose-border bg-white/5 text-slate-400'
            }`}
          >
            {showOutline ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
            Proposed Outline
          </button>

          <div className="flex items-center gap-2 rounded-xl border border-pose-border bg-[#0d0d17] px-3 py-1.5">
            <span className="text-xs text-slate-400">Opacity</span>
            <input
              type="range"
              min={0.2}
              max={1}
              step={0.1}
              value={opacity}
              onChange={(e) => setOpacity(parseFloat(e.target.value))}
              className="w-24 accent-purple-500"
            />
          </div>
        </div>
      </div>

      <div className="relative flex min-h-[420px] items-center justify-center overflow-hidden rounded-xl bg-[#09090f] p-4">
        {loading ? (
          <div className="flex flex-col items-center gap-2 text-slate-400">
            <Loader2 className="h-8 w-8 animate-spin text-purple-400" />
            <span className="text-sm">Generating aligned overlay...</span>
          </div>
        ) : (
          <img
            src={overlayUrl || originalImageUrl}
            alt="Pose overlay comparison"
            className="max-h-[600px] w-full rounded-lg object-contain"
          />
        )}
      </div>
    </div>
  )
}
