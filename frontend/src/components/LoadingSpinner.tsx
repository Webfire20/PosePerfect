import { motion } from 'framer-motion'
import { Loader2 } from 'lucide-react'

interface LoadingSpinnerProps {
  message?: string
}

export default function LoadingSpinner({
  message = 'Analyzing posture, extracting landmarks & generating outline...',
}: LoadingSpinnerProps) {
  return (
    <motion.div
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      className="flex flex-col items-center justify-center rounded-2xl border border-purple-500/30 bg-pose-card p-12 text-center"
    >
      <div className="relative flex h-16 w-16 items-center justify-center rounded-full bg-purple-600/20">
        <Loader2 className="h-9 w-9 animate-spin text-purple-400" />
      </div>
      <p className="mt-4 text-lg font-semibold text-white">Analyzing Pose</p>
      <p className="mt-1 max-w-md text-sm text-slate-400">{message}</p>
    </motion.div>
  )
}
