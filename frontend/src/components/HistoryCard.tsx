import { Calendar, Eye, Trash2 } from 'lucide-react'
import type { EvaluationSummary } from '../types'

interface HistoryCardProps {
  item: EvaluationSummary
  onView: (id: string) => void
  onDelete: (id: string) => void
}

export default function HistoryCard({ item, onView, onDelete }: HistoryCardProps) {
  const dateStr = new Date(item.created_at).toLocaleString()

  return (
    <div className="flex flex-col overflow-hidden rounded-2xl border border-pose-border bg-pose-card transition hover:border-purple-500/40">
      <div className="grid grid-cols-2 gap-1 bg-[#0a0a12] p-2">
        <img
          src={item.skeleton_image_path || item.image_path}
          alt="Original pose"
          className="h-40 w-full rounded-lg object-cover"
        />
        <img
          src={item.outline_image_path || item.image_path}
          alt="Recommended outline"
          className="h-40 w-full rounded-lg bg-[#14141e] object-contain"
        />
      </div>

      <div className="flex flex-1 flex-col justify-between p-4">
        <div>
          <div className="flex items-center justify-between">
            <span className="rounded-full bg-purple-600/20 px-2.5 py-0.5 text-xs font-medium capitalize text-purple-300">
              {item.category?.replace('_', ' ') || 'general'}
            </span>
            <span className="text-sm font-bold text-white">
              {Math.round(item.pose_score)} / 100
            </span>
          </div>

          <h3 className="mt-2.5 text-sm font-semibold text-white">
            {item.recommended_pose_name || 'Pose Evaluation'}
          </h3>
          <p className="mt-1 flex items-center gap-1.5 text-xs text-slate-400">
            <Calendar className="h-3.5 w-3.5" />
            {dateStr}
          </p>
        </div>

        <div className="mt-4 flex items-center gap-2">
          <button
            type="button"
            onClick={() => onView(item.id)}
            className="flex flex-1 items-center justify-center gap-1.5 rounded-xl bg-purple-600 px-3 py-2 text-xs font-semibold text-white hover:bg-purple-500"
          >
            <Eye className="h-3.5 w-3.5" />
            Open
          </button>
          <button
            type="button"
            onClick={() => onDelete(item.id)}
            className="rounded-xl border border-pose-border bg-white/5 p-2 text-slate-400 hover:border-red-500/40 hover:bg-red-500/10 hover:text-red-300"
            aria-label="Delete evaluation"
          >
            <Trash2 className="h-4 w-4" />
          </button>
        </div>
      </div>
    </div>
  )
}
