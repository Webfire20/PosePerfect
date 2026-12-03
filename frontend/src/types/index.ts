export interface Landmark {
  id: number
  name: string
  x: number
  y: number
  z: number
  visibility: number
  pixel_x?: number
  pixel_y?: number
}

export interface Keypoint {
  x: number
  y: number
  z?: number
  visibility?: number
}

export interface RecommendedPose {
  id: string
  name: string
  category: string
  description: string
  similarity_score: number
  keypoints: Keypoint[]
}

export interface EvaluationResult {
  evaluation_id: string
  landmarks: Landmark[]
  full_body_visible: boolean
  pose_score: number
  suggestions: string[]
  feature_scores: Record<string, number>
  recommended_pose: RecommendedPose
  original_image_url: string
  skeleton_image_url: string
  outline_image_url: string
  category: string
}

export interface ReferencePose {
  id: string
  name: string
  category: string
  description: string
  keypoints: Keypoint[]
}

export interface EvaluationSummary {
  id: string
  image_path: string
  skeleton_image_path?: string
  pose_score: number
  recommended_pose_name?: string
  recommended_pose_category?: string
  outline_image_path?: string
  category: string
  created_at: string
}

export interface CategoryInfo {
  id: string
  name: string
  count: number
}
