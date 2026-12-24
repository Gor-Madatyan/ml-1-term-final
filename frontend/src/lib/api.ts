import type { ModelInfo, Passenger, Prediction, RealPassenger, TreePath } from './types'

async function request<T>(path: string, body?: unknown, signal?: AbortSignal): Promise<T> {
  const response = await fetch(`/api${path}`, {
    signal,
    ...(body !== undefined && {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
  })
  if (!response.ok) throw new Error(`${path} answered ${response.status}`)
  return response.json() as Promise<T>
}

export const getModel = () => request<ModelInfo>('/model')
export const getRealPassenger = () => request<RealPassenger>('/passengers/random')
export const predict = (passenger: Passenger, signal: AbortSignal) =>
  request<Prediction>('/predict', passenger, signal)
export const getTreePath = (tree: number, passenger: Passenger, signal: AbortSignal) =>
  request<TreePath>(`/trees/${tree}/path`, passenger, signal)
