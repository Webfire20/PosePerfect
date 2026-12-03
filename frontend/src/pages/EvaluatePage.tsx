import { useEffect, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { AlertCircle, Sparkles } from 'lucide-react'
import ImageUploader from '../components/ImageUploader'
import LoadingSpinner from '../components/LoadingSpinner'
import EvaluationDashboard from '../components/EvaluationDashboard'
import OverlayViewer from '../components/OverlayViewer'
import { evaluatePose, getEvaluation } from '../services/api'
import type { EvaluationResult } from '../types'

const CATEGORIES = [
  { value: 'general', label: 'General / Auto' },
  { value: 'casual', label: 'Casual' },
  { value: 'portrait', label: 'Portrait' },
  { value: 'fashion', label: 'Fashion' },
  { value: 'professional', label: 'Professional' },
  { value: 'full_body', label: 'Full-Body' },
]

export default function EvaluatePage() {
  const [searchParams] = useSearchParams()
  const initialMode = searchParams.get('mode') === 'camera' ? 'camera' : 'upload'
  const initialCat = searchParams.get('category') || 'general'
  const reopenId = searchParams.get('id')

  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [category, setCategory] = useState<string>(initialCat)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [result, setResult] = useState<EvaluationResult | null>(null)
  const [showOverlay, setShowOverlay] = useState(false)

  useEffect(() => {
    if (!reopenId) return
    const loadSaved = async () => {
      setLoading(true)
      setError(null)
      try {
        const data = await getEvaluation(reopenId)
        setResult({
          evaluation_id: data.id,
          landmarks: data.landmarks || [],
          full_body_visible: true,
          pose_score: data.pose_score,
          suggestions: data.suggestions || [],
          feature_scores: data.feature_scores || {},
          recommended_pose: {
            id: data.recommended_pose_id || '',
            name: data.recommended_pose_name || 'Recommended Pose',
            category: data.recommended_pose_category || 'general',
            description: '',
            similarity_score: 0,
            keypoints: [],
          },
          original_image_url: data.image_path,
          skeleton_image_url: data.skeleton_image_path || data.image_path,
          outline_image_url: data.outline_image_path || '',
          category: data.category || 'general',
        })
      } catch {
        setError('Could not load saved evaluation.')
      } finally {
        setLoading(false)
      }
    }
    loadSaved()
  }, [reopenId])

  const handleAnalyze = async () => {
    if (!selectedFile) return
    setLoading(true)
    setError(null)
    setShowOverlay(false)
    try {
      const res = await evaluatePose(selectedFile, category)
      setResult(res)
    } catch (err: any) {
      const msg =
        err?.response?.data?.detail ||
        'Failed to evaluate pose. Make sure a person is clearly visible and the backend server is running.'
      setError(msg)
    } finally {
      setLoading(false)
    }
  }

  const handleReset = () => {
    setSelectedFile(null)
    setPreviewUrl(null)
    setResult(null)
    setError(null)
    setShowOverlay(false)
  }

  return (
    <div className="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8">
      <div className="mb-6 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white">Pose Evaluation</h1>
          <p className="text-sm text-slate-400">
            Upload a full-body photo to analyze posture and view your recommended pose outline
          </p>
        </div>

        {!result && (
          <div className="flex items-center gap-3">
            <label className="text-xs font-medium text-slate-400" htmlFor="pose-category">
              Style:
            </label>
            <select
              id="pose-category"
              value={category}
              onChange={(e) => setCategory(e.target.value)}
              className="rounded-xl border border-pose-border bg-pose-card px-3.5 py-2 text-sm text-white focus:border-purple-500 focus:outline-none"
            >
              {CATEGORIES.map((c) => (
                <option key={c.value} value={c.value}>
                  {c.label}
                </option>
              ))}
            </select>
          </div>
        )}
      </div>

      {error && (
        <div className="mb-6 flex items-center gap-3 rounded-2xl border border-red-500/40 bg-red-500/10 p-4 text-sm text-red-200">
          <AlertCircle className="h-5 w-5 shrink-0 text-red-400" />
          <span>{error}</span>
        </div>
      )}

      {loading ? (
        <LoadingSpinner />
      ) : result ? (
        showOverlay ? (
          <OverlayViewer
            evaluationId={result.evaluation_id}
            originalImageUrl={result.original_image_url}
            onBack={() => setShowOverlay(false)}
          />
        ) : (
          <EvaluationDashboard
            result={result}
            onViewOverlay={() => setShowOverlay(true)}
            onReset={handleReset}
          />
        )
      ) : (
        <div className="space-y-6">
          <ImageUploader
            onImageSelected={(file, url) => {
              setSelectedFile(file)
              setPreviewUrl(url)
              setError(null)
            }}
            selectedPreview={previewUrl}
            onClear={handleReset}
            initialMode={initialMode}
          />

          {selectedFile && (
            <div className="flex justify-center">
              <button
                type="button"
                onClick={handleAnalyze}
                className="flex items-center gap-2 rounded-xl bg-purple-600 px-8 py-3.5 text-sm font-semibold text-white shadow-lg shadow-purple-600/30 transition hover:bg-purple-500"
              >
                <Sparkles className="h-4 w-4" />
                Analyze Pose
              </button>
            </div>
          )}
        </div>
      )}
    </div>
  )
}
