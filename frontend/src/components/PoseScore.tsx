import { motion } from 'framer-motion'

interface PoseScoreProps {
  score: number
}

export default function PoseScore({ score }: PoseScoreProps) {
  const clamped = Math.max(0, Math.min(100, score))
  const radius = 56
  const circumference = 2 * Math.PI * radius
  const strokeDashoffset = circumference - (clamped / 100) * circumference

  const getColor = (s: number) => {
    if (s >= 70) return '#22c55e'
    if (s >= 45) return '#eab308'
    return '#ef4444'
  }

  const getLabel = (s: number) => {
    if (s >= 85) return 'Excellent Pose'
    if (s >= 70) return 'Strong Pose'
    if (s >= 50) return 'Good Foundation'
    return 'Needs Adjustment'
  }

  const strokeColor = getColor(clamped)

  return (
    <div className="flex flex-col items-center justify-center rounded-2xl border border-pose-border bg-[#0f0f1a] p-5">
      <div className="relative flex h-36 w-36 items-center justify-center">
        <svg className="h-full w-full -rotate-90" viewBox="0 0 136 136">
          <circle
            cx="68"
            cy="68"
            r={radius}
            fill="none"
            stroke="#222238"
            strokeWidth="10"
          />
          <motion.circle
            cx="68"
            cy="68"
            r={radius}
            fill="none"
            stroke={strokeColor}
            strokeWidth="10"
            strokeLinecap="round"
            strokeDasharray={circumference}
            initial={{ strokeDashoffset: circumference }}
            animate={{ strokeDashoffset }}
            transition={{ duration: 0.9, ease: 'easeOut' }}
          />
        </svg>
        <div className="absolute inset-0 flex flex-col items-center justify-center">
          <span className="text-3xl font-bold text-white">{Math.round(clamped)}</span>
          <span className="text-xs text-slate-400">out of 100</span>
        </div>
      </div>
      <p className="mt-2 text-sm font-semibold text-purple-300">{getLabel(clamped)}</p>
    </div>
  )
}
