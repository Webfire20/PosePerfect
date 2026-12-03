import { motion } from 'framer-motion'
import { Download, Layers, Sparkles } from 'lucide-react'
import type { EvaluationResult } from '../types'
import PoseScore from './PoseScore'
import SuggestionsList from './SuggestionsList'

interface EvaluationDashboardProps {
  result: EvaluationResult
  onViewOverlay: () => void
  onReset: () => void
}

export default function EvaluationDashboard({
  result,
  onViewOverlay,
  onReset,
}: EvaluationDashboardProps) {
  const handleDownloadOutline = () => {
    const link = document.createElement('a')
    link.href = result.outline_image_url
    link.download = `poseperfect_outline_${result.evaluation_id}.png`
    document.body.appendChild(link)
    link.click()
    document.body.removeChild(link)
  }

  return (
    <motion.div
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      className="space-y-6"
    >
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Left Panel: Original Photograph */}
        <div className="flex flex-col rounded-2xl border border-pose-border bg-pose-card p-5 lg:col-span-4">
          <div className="mb-4 flex items-center justify-between border-b border-purple-500/30 pb-3">
            <h2 className="text-base font-semibold text-white">Original Photograph</h2>
            <span className="rounded-full bg-purple-600/20 px-2.5 py-0.5 text-xs font-medium text-purple-300">
              Purple Skeleton
            </span>
          </div>
          <div className="flex flex-1 items-center justify-center overflow-hidden rounded-xl bg-[#0a0a12] p-2">
            <img
              src={result.skeleton_image_url}
              alt="Original photograph with detected purple pose skeleton"
              className="max-h-[480px] w-full rounded-lg object-contain"
            />
          </div>
        </div>

        {/* Center Panel: Proposed Pose Outline */}
        <div className="flex flex-col rounded-2xl border border-purple-500/60 bg-pose-card p-5 shadow-[0_0_30px_rgba(147,51,234,0.16)] lg:col-span-4">
          <div className="mb-4 flex items-center justify-between border-b border-purple-500/40 pb-3">
            <h2 className="text-base font-semibold text-white">Proposed Pose (Outline)</h2>
            <span className="rounded-full bg-purple-600/30 px-2.5 py-0.5 text-xs font-medium text-purple-200">
              {result.recommended_pose?.name || 'Recommended'}
            </span>
          </div>
          <div className="flex flex-1 items-center justify-center overflow-hidden rounded-xl bg-[#14141e] p-2">
            <img
              src={result.outline_image_url}
              alt="Proposed full-body pose outline"
              className="max-h-[480px] w-full rounded-lg object-contain"
            />
          </div>
          {result.recommended_pose?.description && (
            <p className="mt-3 text-xs text-slate-400">
              {result.recommended_pose.description}
            </p>
          )}
        </div>

        {/* Right Panel: Evaluation Results */}
        <div className="flex flex-col justify-between space-y-5 rounded-2xl border border-pose-border bg-pose-card p-5 lg:col-span-4">
          <div className="space-y-5">
            <div className="flex items-center justify-between border-b border-pose-border pb-3">
              <h2 className="text-base font-semibold text-white">Evaluation Results</h2>
              <span className="rounded-full border border-purple-500/30 bg-purple-500/10 px-2.5 py-0.5 text-xs capitalize text-purple-300">
                {result.category.replace('_', ' ')}
              </span>
            </div>

            <PoseScore score={result.pose_score} />

            <SuggestionsList suggestions={result.suggestions} />
          </div>

          <div className="space-y-2.5 pt-2">
            <button
              type="button"
              onClick={onViewOverlay}
              className="flex w-full items-center justify-center gap-2 rounded-xl bg-purple-600 px-4 py-3 text-sm font-semibold text-white shadow-lg shadow-purple-600/25 transition hover:bg-purple-500"
            >
              <Layers className="h-4 w-4" />
              View Overlay
            </button>
            <div className="grid grid-cols-2 gap-2.5">
              <button
                type="button"
                onClick={handleDownloadOutline}
                className="flex items-center justify-center gap-1.5 rounded-xl border border-pose-border bg-white/5 px-3 py-2.5 text-xs font-medium text-slate-200 hover:bg-white/10"
              >
                <Download className="h-3.5 w-3.5" />
                Download Outline
              </button>
              <button
                type="button"
                onClick={onReset}
                className="flex items-center justify-center gap-1.5 rounded-xl border border-pose-border bg-white/5 px-3 py-2.5 text-xs font-medium text-slate-200 hover:bg-white/10"
              >
                <Sparkles className="h-3.5 w-3.5" />
                New Photo
              </button>
            </div>
          </div>
        </div>
      </div>
    </motion.div>
  )
}
