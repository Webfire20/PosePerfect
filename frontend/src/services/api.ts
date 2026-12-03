import axios from 'axios'
import type {
  CategoryInfo,
  EvaluationResult,
  EvaluationSummary,
  Keypoint,
  Landmark,
  RecommendedPose,
  ReferencePose,
} from '../types'

const api = axios.create({
  baseURL: '/api',
})

export async function evaluatePose(
  file: File,
  category: string = 'general'
): Promise<EvaluationResult> {
  const formData = new FormData()
  formData.append('file', file)
  formData.append('category', category)
  const res = await api.post<EvaluationResult>('/evaluate-pose', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
  })
  return res.data
}

export async function recommendPose(
  landmarks: Landmark[],
  category: string = 'general'
): Promise<RecommendedPose> {
  const res = await api.post<RecommendedPose>('/recommend-pose', {
    landmarks,
    category,
  })
  return res.data
}

export async function generateOutline(
  keypoints: Keypoint[],
  width: number = 800,
  height: number = 1200
): Promise<string> {
  const res = await api.post<{ outline_image_url: string }>('/generate-outline', {
    keypoints,
    width,
    height,
  })
  return res.data.outline_image_url
}

export async function generateOverlay(
  evaluationId: string,
  showSkeleton: boolean = true,
  outlineOpacity: number = 0.75
): Promise<string> {
  const res = await api.post<{ overlay_image_url: string }>('/generate-overlay', {
    evaluation_id: evaluationId,
    show_skeleton: showSkeleton,
    outline_opacity: outlineOpacity,
  })
  return res.data.overlay_image_url
}

export async function getReferencePoses(
  category?: string
): Promise<ReferencePose[]> {
  const params = category && category !== 'all' ? { category } : {}
  const res = await api.get<ReferencePose[]>('/reference-poses', { params })
  return res.data
}

export async function getReferencePose(poseId: string): Promise<ReferencePose> {
  const res = await api.get<ReferencePose>(`/reference-poses/${poseId}`)
  return res.data
}

export async function getPoseCategories(): Promise<CategoryInfo[]> {
  const res = await api.get<CategoryInfo[]>('/pose-categories')
  return res.data
}

export async function getEvaluationHistory(): Promise<EvaluationSummary[]> {
  const res = await api.get<EvaluationSummary[]>('/evaluation-history')
  return res.data
}

export async function getEvaluation(evaluationId: string): Promise<any> {
  const res = await api.get(`/evaluations/${evaluationId}`)
  return res.data
}

export async function deleteEvaluation(evaluationId: string): Promise<void> {
  await api.delete(`/evaluations/${evaluationId}`)
}
