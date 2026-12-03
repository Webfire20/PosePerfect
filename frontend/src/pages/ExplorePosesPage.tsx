import { useEffect, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { Loader2, Search, X } from 'lucide-react'
import PoseCard from '../components/PoseCard'
import { generateOutline, getReferencePoses } from '../services/api'
import type { ReferencePose } from '../types'

const CATEGORY_TABS = [
  { id: 'all', label: 'All Poses' },
  { id: 'casual', label: 'Casual' },
  { id: 'portrait', label: 'Portrait' },
  { id: 'fashion', label: 'Fashion' },
  { id: 'professional', label: 'Professional' },
  { id: 'full_body', label: 'Full-Body' },
]

export default function ExplorePosesPage() {
  const navigate = useNavigate()
  const [poses, setPoses] = useState<ReferencePose[]>([])
  const [loading, setLoading] = useState(true)
  const [activeCategory, setActiveCategory] = useState('all')
  const [search, setSearch] = useState('')
  const [selectedPose, setSelectedPose] = useState<ReferencePose | null>(null)
  const [modalOutlineUrl, setModalOutlineUrl] = useState<string | null>(null)
  const [modalLoading, setModalLoading] = useState(false)

  useEffect(() => {
    const load = async () => {
      setLoading(true)
      try {
        const data = await getReferencePoses(activeCategory)
        setPoses(data)
      } catch {
        setPoses([])
      } finally {
        setLoading(false)
      }
    }
    load()
  }, [activeCategory])

  const openPoseModal = async (pose: ReferencePose) => {
    setSelectedPose(pose)
    setModalOutlineUrl(null)
    setModalLoading(true)
    try {
      const url = await generateOutline(pose.keypoints)
      setModalOutlineUrl(url)
    } catch {
      setModalOutlineUrl(null)
    } finally {
      setModalLoading(false)
    }
  }

  const filtered = poses.filter(
    (p) =>
      p.name.toLowerCase().includes(search.toLowerCase()) ||
      p.description.toLowerCase().includes(search.toLowerCase())
  )

  return (
    <div className="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8">
      <div className="mb-6 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white">Explore Reference Poses</h1>
          <p className="text-sm text-slate-400">
            Browse curated photography poses and compare your own photo against any style
          </p>
        </div>

        <div className="relative w-full sm:w-72">
          <Search className="absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search poses..."
            className="w-full rounded-xl border border-pose-border bg-pose-card py-2 pl-9 pr-4 text-sm text-white placeholder:text-slate-500 focus:border-purple-500 focus:outline-none"
          />
        </div>
      </div>

      {/* Category Tabs */}
      <div className="mb-6 flex flex-wrap gap-2">
        {CATEGORY_TABS.map((tab) => (
          <button
            key={tab.id}
            type="button"
            onClick={() => setActiveCategory(tab.id)}
            className={`rounded-xl px-4 py-2 text-xs font-semibold transition ${
              activeCategory === tab.id
                ? 'bg-purple-600 text-white'
                : 'border border-pose-border bg-pose-card text-slate-300 hover:bg-white/5'
            }`}
          >
            {tab.label}
          </button>
        ))}
      </div>

      {loading ? (
        <div className="flex justify-center py-20">
          <Loader2 className="h-8 w-8 animate-spin text-purple-400" />
        </div>
      ) : filtered.length === 0 ? (
        <div className="rounded-2xl border border-pose-border bg-pose-card p-12 text-center text-slate-400">
          No reference poses found. Make sure the backend server is running.
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-6 sm:grid-cols-2 lg:grid-cols-3">
          {filtered.map((pose) => (
            <PoseCard key={pose.id} pose={pose} onSelect={openPoseModal} />
          ))}
        </div>
      )}

      {/* Pose Detail Modal */}
      {selectedPose && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm">
          <div className="relative w-full max-w-lg rounded-2xl border border-purple-500/40 bg-pose-card p-6">
            <button
              type="button"
              onClick={() => setSelectedPose(null)}
              className="absolute right-4 top-4 rounded-lg p-1.5 text-slate-400 hover:bg-white/10 hover:text-white"
            >
              <X className="h-5 w-5" />
            </button>

            <span className="rounded-full bg-purple-600/20 px-2.5 py-0.5 text-xs font-medium capitalize text-purple-300">
              {selectedPose.category.replace('_', ' ')}
            </span>
            <h2 className="mt-2 text-xl font-bold text-white">{selectedPose.name}</h2>
            <p className="mt-1 text-sm text-slate-400">{selectedPose.description}</p>

            <div className="mt-4 flex h-80 items-center justify-center overflow-hidden rounded-xl bg-[#14141e] p-2">
              {modalLoading ? (
                <Loader2 className="h-8 w-8 animate-spin text-purple-400" />
              ) : modalOutlineUrl ? (
                <img
                  src={modalOutlineUrl}
                  alt={selectedPose.name}
                  className="h-full w-full object-contain"
                />
              ) : (
                <p className="text-xs text-slate-400">Preview unavailable</p>
              )}
            </div>

            <div className="mt-5 flex justify-end gap-3">
              <button
                type="button"
                onClick={() => setSelectedPose(null)}
                className="rounded-xl border border-pose-border px-4 py-2 text-xs font-medium text-slate-300 hover:bg-white/5"
              >
                Close
              </button>
              <button
                type="button"
                onClick={() => navigate(`/evaluate?category=${selectedPose.category}`)}
                className="rounded-xl bg-purple-600 px-5 py-2 text-xs font-semibold text-white hover:bg-purple-500"
              >
                Compare My Photo
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
