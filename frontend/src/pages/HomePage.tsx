import { Link } from 'react-router-dom'
import { motion } from 'framer-motion'
import { Camera, Layers, Sparkles, Upload, Zap } from 'lucide-react'

export default function HomePage() {
  return (
    <div className="mx-auto max-w-7xl px-4 py-12 sm:px-6 lg:px-8">
      {/* Hero Section */}
      <motion.section
        initial={{ opacity: 0, y: 16 }}
        animate={{ opacity: 1, y: 0 }}
        className="relative overflow-hidden rounded-3xl border border-purple-500/30 bg-gradient-to-br from-[#170f29] via-[#10101c] to-[#09090f] p-8 sm:p-14"
      >
        <div className="max-w-3xl">
          <div className="inline-flex items-center gap-2 rounded-full border border-purple-500/40 bg-purple-600/15 px-3.5 py-1 text-xs font-semibold text-purple-300">
            <Sparkles className="h-3.5 w-3.5" />
            ML-Powered Photography Pose Coach
          </div>
          <h1 className="mt-5 text-4xl font-extrabold tracking-tight text-white sm:text-5xl lg:text-6xl">
            PosePerfect <span className="text-purple-400">AI</span>
          </h1>
          <p className="mt-4 text-lg text-slate-300">
            Upload a full-body photograph or capture one with your camera. Our Machine Learning
            pipeline evaluates your posture, scores your pose out of 100, and generates a clean{' '}
            <span className="font-semibold text-white">full-body white contour outline</span> of an
            improved pose alongside your photo.
          </p>

          <div className="mt-8 flex flex-wrap gap-4">
            <Link
              to="/evaluate"
              className="flex items-center gap-2 rounded-xl bg-purple-600 px-6 py-3.5 text-sm font-semibold text-white shadow-lg shadow-purple-600/30 transition hover:bg-purple-500"
            >
              <Upload className="h-4 w-4" />
              Upload Photograph
            </Link>
            <Link
              to="/evaluate?mode=camera"
              className="flex items-center gap-2 rounded-xl border border-purple-500/40 bg-white/5 px-6 py-3.5 text-sm font-semibold text-purple-200 transition hover:bg-purple-600/20"
            >
              <Camera className="h-4 w-4" />
              Capture with Camera
            </Link>
          </div>
        </div>
      </motion.section>

      {/* Feature Highlights */}
      <section className="mt-12 grid grid-cols-1 gap-6 md:grid-cols-3">
        <div className="rounded-2xl border border-pose-border bg-pose-card p-6">
          <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-purple-600/20 text-purple-400">
            <Zap className="h-5 w-5" />
          </div>
          <h3 className="mt-4 text-lg font-semibold text-white">AI Pose Analysis</h3>
          <p className="mt-2 text-sm text-slate-400">
            Detects 33 body landmarks with MediaPipe Pose, extracts joint angles, alignment, and
            symmetry, and scores your pose with a trained ML model.
          </p>
        </div>

        <div className="rounded-2xl border border-pose-border bg-pose-card p-6">
          <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-purple-600/20 text-purple-400">
            <Sparkles className="h-5 w-5" />
          </div>
          <h3 className="mt-4 text-lg font-semibold text-white">Full-Body Outline</h3>
          <p className="mt-2 text-sm text-slate-400">
            Recommends a style-matched reference pose and renders it as a clean, continuous white
            human body contour—not a stick figure.
          </p>
        </div>

        <div className="rounded-2xl border border-pose-border bg-pose-card p-6">
          <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-purple-600/20 text-purple-400">
            <Layers className="h-5 w-5" />
          </div>
          <h3 className="mt-4 text-lg font-semibold text-white">Overlay Comparison</h3>
          <p className="mt-2 text-sm text-slate-400">
            Switch to View Overlay to align the proposed pose outline directly over your photograph
            and see exact posture adjustments.
          </p>
        </div>
      </section>

      {/* How It Works */}
      <section className="mt-12 rounded-2xl border border-pose-border bg-pose-card p-8">
        <h2 className="text-xl font-bold text-white">How It Works</h2>
        <div className="mt-6 grid grid-cols-1 gap-6 sm:grid-cols-4">
          {[
            { step: '01', title: 'Upload or Capture', desc: 'Select a full-body photo or snap one via webcam.' },
            { step: '02', title: 'Pose Detection', desc: '33 body landmarks & purple skeleton are extracted.' },
            { step: '03', title: 'ML Evaluation', desc: 'RandomForest/MLP scores posture & gives suggestions.' },
            { step: '04', title: 'Outline & Overlay', desc: 'View & download the recommended body contour.' },
          ].map((item) => (
            <div key={item.step} className="rounded-xl border border-pose-border/70 bg-[#0d0d17] p-4">
              <span className="text-xs font-bold text-purple-400">STEP {item.step}</span>
              <h3 className="mt-1.5 text-sm font-semibold text-white">{item.title}</h3>
              <p className="mt-1 text-xs text-slate-400">{item.desc}</p>
            </div>
          ))}
        </div>
      </section>
    </div>
  )
}
