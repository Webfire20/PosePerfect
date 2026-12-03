import { useRef, useState } from 'react'
import { Camera, Upload, X, RefreshCw } from 'lucide-react'

interface ImageUploaderProps {
  onImageSelected: (file: File, previewUrl: string) => void
  selectedPreview: string | null
  onClear: () => void
  initialMode?: 'upload' | 'camera'
}

export default function ImageUploader({
  onImageSelected,
  selectedPreview,
  onClear,
  initialMode = 'upload',
}: ImageUploaderProps) {
  const fileInputRef = useRef<HTMLInputElement>(null)
  const videoRef = useRef<HTMLVideoElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)

  const [isDragging, setIsDragging] = useState(false)
  const [cameraActive, setCameraActive] = useState(false)
  const [cameraError, setCameraError] = useState<string | null>(null)
  const [stream, setStream] = useState<MediaStream | null>(null)

  const handleFile = (file: File) => {
    const validTypes = ['image/jpeg', 'image/jpg', 'image/png']
    if (!validTypes.includes(file.type)) {
      setCameraError('Please upload a JPG, JPEG, or PNG image.')
      return
    }
    setCameraError(null)
    const url = URL.createObjectURL(file)
    onImageSelected(file, url)
  }

  const startCamera = async () => {
    setCameraError(null)
    try {
      const mediaStream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 } },
      })
      setStream(mediaStream)
      setCameraActive(true)
      setTimeout(() => {
        if (videoRef.current) {
          videoRef.current.srcObject = mediaStream
        }
      }, 50)
    } catch {
      setCameraError('Could not access webcam. Please check camera permissions or upload a photo.')
    }
  }

  const stopCamera = () => {
    if (stream) {
      stream.getTracks().forEach((t) => t.stop())
      setStream(null)
    }
    setCameraActive(false)
  }

  const capturePhoto = () => {
    if (!videoRef.current || !canvasRef.current) return
    const video = videoRef.current
    const canvas = canvasRef.current
    canvas.width = video.videoWidth || 640
    canvas.height = video.videoHeight || 480
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height)
    canvas.toBlob((blob) => {
      if (!blob) return
      const file = new File([blob], `capture_${Date.now()}.jpg`, { type: 'image/jpeg' })
      const url = URL.createObjectURL(blob)
      stopCamera()
      onImageSelected(file, url)
    }, 'image/jpeg', 0.92)
  }

  if (selectedPreview) {
    return (
      <div className="relative overflow-hidden rounded-2xl border border-purple-500/40 bg-pose-card p-4">
        <button
          type="button"
          onClick={onClear}
          className="absolute right-6 top-6 z-10 flex items-center gap-1.5 rounded-lg bg-black/70 px-3 py-1.5 text-xs font-medium text-slate-200 backdrop-blur hover:bg-red-600/80"
        >
          <RefreshCw className="h-3.5 w-3.5" />
          Change Photo
        </button>
        <img
          src={selectedPreview}
          alt="Selected photograph"
          className="mx-auto max-h-[420px] rounded-xl object-contain"
        />
      </div>
    )
  }

  if (cameraActive) {
    return (
      <div className="rounded-2xl border border-purple-500/40 bg-pose-card p-4">
        <div className="relative overflow-hidden rounded-xl bg-black">
          <video
            ref={videoRef}
            autoPlay
            playsInline
            muted
            className="mx-auto max-h-[420px] w-full object-contain"
          />
          <canvas ref={canvasRef} className="hidden" />
        </div>
        <div className="mt-4 flex items-center justify-center gap-3">
          <button
            type="button"
            onClick={capturePhoto}
            className="flex items-center gap-2 rounded-xl bg-purple-600 px-5 py-2.5 text-sm font-semibold text-white hover:bg-purple-500"
          >
            <Camera className="h-4 w-4" />
            Capture Photo
          </button>
          <button
            type="button"
            onClick={stopCamera}
            className="flex items-center gap-2 rounded-xl border border-pose-border bg-white/5 px-4 py-2.5 text-sm font-medium text-slate-300 hover:bg-white/10"
          >
            <X className="h-4 w-4" />
            Cancel
          </button>
        </div>
      </div>
    )
  }

  return (
    <div className="space-y-3">
      <div
        onDragOver={(e) => {
          e.preventDefault()
          setIsDragging(true)
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={(e) => {
          e.preventDefault()
          setIsDragging(false)
          const f = e.dataTransfer.files?.[0]
          if (f) handleFile(f)
        }}
        onClick={() => fileInputRef.current?.click()}
        className={`flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed p-10 text-center transition-all ${
          isDragging
            ? 'border-purple-400 bg-purple-600/10'
            : 'border-pose-border bg-pose-card hover:border-purple-500/60 hover:bg-[#161626]'
        }`}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept=".jpg,.jpeg,.png,image/jpeg,image/png"
          className="hidden"
          onChange={(e) => {
            const f = e.target.files?.[0]
            if (f) handleFile(f)
          }}
        />
        <div className="flex h-14 w-14 items-center justify-center rounded-2xl bg-purple-600/20 text-purple-400">
          <Upload className="h-7 w-7" />
        </div>
        <h3 className="mt-4 text-base font-semibold text-white">
          Drop your full-body photograph here
        </h3>
        <p className="mt-1 text-sm text-slate-400">
          Supports JPG, JPEG, PNG up to 10 MB
        </p>
        <div className="mt-5 flex flex-wrap items-center justify-center gap-3">
          <span className="rounded-xl bg-purple-600 px-4 py-2 text-sm font-medium text-white">
            Browse Files
          </span>
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation()
              startCamera()
            }}
            className={`flex items-center gap-2 rounded-xl border px-4 py-2 text-sm font-medium transition-colors ${
              initialMode === 'camera'
                ? 'border-purple-500 bg-purple-600/20 text-purple-200'
                : 'border-pose-border bg-white/5 text-slate-200 hover:bg-white/10'
            }`}
          >
            <Camera className="h-4 w-4" />
            Use Webcam
          </button>
        </div>
      </div>

      {cameraError && (
        <p className="rounded-xl border border-red-500/30 bg-red-500/10 px-4 py-2.5 text-sm text-red-300">
          {cameraError}
        </p>
      )}
    </div>
  )
}
