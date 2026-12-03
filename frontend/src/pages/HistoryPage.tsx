import { useEffect, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { History, Loader2 } from 'lucide-react'
import HistoryCard from '../components/HistoryCard'
import { deleteEvaluation, getEvaluationHistory } from '../services/api'
import type { EvaluationSummary } from '../types'

export default function HistoryPage() {
  const navigate = useNavigate()
  const [items, setItems] = useState<EvaluationSummary[]>([])
  const [loading, setLoading] = useState(true)

  const loadHistory = async () => {
    setLoading(true)
    try {
      const data = await getEvaluationHistory()
      setItems(data)
    } catch {
      setItems([])
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    loadHistory()
  }, [])

  const handleDelete = async (id: string) => {
    try {
      await deleteEvaluation(id)
      setItems((prev) => prev.filter((item) => item.id !== id))
    } catch {
      // ignore
    }
  }

  return (
    <div className="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8">
      <div className="mb-6">
        <h1 className="text-2xl font-bold text-white">Evaluation History</h1>
        <p className="text-sm text-slate-400">
          Review previous pose evaluations, scores, and generated outlines
        </p>
      </div>

      {loading ? (
        <div className="flex justify-center py-20">
          <Loader2 className="h-8 w-8 animate-spin text-purple-400" />
        </div>
      ) : items.length === 0 ? (
        <div className="flex flex-col items-center justify-center rounded-2xl border border-pose-border bg-pose-card p-12 text-center">
          <History className="h-10 w-10 text-purple-400/60" />
          <h3 className="mt-3 text-base font-semibold text-white">No Evaluations Yet</h3>
          <p className="mt-1 text-sm text-slate-400">
            Upload a photograph on the Evaluate page to see your pose history here.
          </p>
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-6 sm:grid-cols-2 lg:grid-cols-3">
          {items.map((item) => (
            <HistoryCard
              key={item.id}
              item={item}
              onView={(id) => navigate(`/evaluate?id=${id}`)}
              onDelete={handleDelete}
            />
          ))}
        </div>
      )}
    </div>
  )
}
