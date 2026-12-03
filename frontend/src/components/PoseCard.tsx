import { ArrowRight } from 'lucide-react'
import type { ReferencePose } from '../types'

interface PoseCardProps {
  pose: ReferencePose
  onSelect: (pose: ReferencePose) => void
}

export default function PoseCard({ pose, onSelect }: PoseCardProps) {
  return (
    <div className="group flex flex-col justify-between rounded-2xl border border-pose-border bg-pose-card p-5 transition-all hover:border-purple-500/50 hover:shadow-[0_0_24px_rgba(147,51,234,0.14)]">
      <div>
        <div className="mb-3 flex items-center justify-between">
          <span className="rounded-full bg-purple-600/20 px-2.5 py-0.5 text-xs font-medium capitalize text-purple-300">
            {pose.category.replace('_', ' ')}
          </span>
          <span className="text-xs text-slate-500">{pose.keypoints?.length || 33} pts</span>
        </div>

        {/* Mini SVG pose preview */}
        <div className="mb-4 flex h-44 items-center justify-center rounded-xl bg-[#0c0c16] p-3">
          <svg viewBox="0 0 100 100" className="h-full w-full">
            {pose.keypoints && pose.keypoints.length >= 29 && (
              <g stroke="#e2e8f0" strokeWidth="1.8" fill="none" strokeLinecap="round">
                {/* Head */}
                <circle
                  cx={pose.keypoints[0].x * 100}
                  cy={pose.keypoints[0].y * 100}
                  r="4.5"
                />
                {/* Shoulders */}
                <line
                  x1={pose.keypoints[11].x * 100}
                  y1={pose.keypoints[11].y * 100}
                  x2={pose.keypoints[12].x * 100}
                  y2={pose.keypoints[12].y * 100}
                />
                {/* Left Arm */}
                <polyline
                  points={`${pose.keypoints[11].x * 100},${pose.keypoints[11].y * 100} ${pose.keypoints[13].x * 100},${pose.keypoints[13].y * 100} ${pose.keypoints[15].x * 100},${pose.keypoints[15].y * 100}`}
                />
                {/* Right Arm */}
                <polyline
                  points={`${pose.keypoints[12].x * 100},${pose.keypoints[12].y * 100} ${pose.keypoints[14].x * 100},${pose.keypoints[14].y * 100} ${pose.keypoints[16].x * 100},${pose.keypoints[16].y * 100}`}
                />
                {/* Torso */}
                <line
                  x1={pose.keypoints[11].x * 100}
                  y1={pose.keypoints[11].y * 100}
                  x2={pose.keypoints[23].x * 100}
                  y2={pose.keypoints[23].y * 100}
                />
                <line
                  x1={pose.keypoints[12].x * 100}
                  y1={pose.keypoints[12].y * 100}
                  x2={pose.keypoints[24].x * 100}
                  y2={pose.keypoints[24].y * 100}
                />
                <line
                  x1={pose.keypoints[23].x * 100}
                  y1={pose.keypoints[23].y * 100}
                  x2={pose.keypoints[24].x * 100}
                  y2={pose.keypoints[24].y * 100}
                />
                {/* Left Leg */}
                <polyline
                  points={`${pose.keypoints[23].x * 100},${pose.keypoints[23].y * 100} ${pose.keypoints[25].x * 100},${pose.keypoints[25].y * 100} ${pose.keypoints[27].x * 100},${pose.keypoints[27].y * 100}`}
                />
                {/* Right Leg */}
                <polyline
                  points={`${pose.keypoints[24].x * 100},${pose.keypoints[24].y * 100} ${pose.keypoints[26].x * 100},${pose.keypoints[26].y * 100} ${pose.keypoints[28].x * 100},${pose.keypoints[28].y * 100}`}
                />
              </g>
            )}
          </svg>
        </div>

        <h3 className="text-base font-semibold text-white">{pose.name}</h3>
        <p className="mt-1 line-clamp-2 text-xs text-slate-400">{pose.description}</p>
      </div>

      <button
        type="button"
        onClick={() => onSelect(pose)}
        className="mt-4 flex w-full items-center justify-center gap-1.5 rounded-xl border border-purple-500/30 bg-purple-600/15 px-3 py-2 text-xs font-semibold text-purple-200 transition hover:bg-purple-600 hover:text-white"
      >
        View & Compare
        <ArrowRight className="h-3.5 w-3.5" />
      </button>
    </div>
  )
}
