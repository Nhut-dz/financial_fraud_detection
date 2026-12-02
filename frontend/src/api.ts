export const API_URL: string = import.meta.env.VITE_API_URL ?? 'http://localhost:8000'

export type RiskLevel = 'High' | 'Medium' | 'Low'

export interface Reason {
  source: 'fraud' | 'anomaly'
  feature: string
  label: string
  value: number
  contribution: number
}

export interface Transaction {
  trans_num: string
  cc_num: number
  trans_time: string
  amt: number
  category: string
  merchant: string | null
  merch_lat: number
  merch_long: number
  is_fraud: number | null
  source: 'train' | 'test' | 'api'
  fraud_score: number | null
  anomaly_score: number | null
  risk_level: RiskLevel | null
  reasons: Reason[]
}

export interface ScoreRequest {
  cc_num: number
  trans_time?: string
  amt: number
  category: string
  merch_lat: number
  merch_long: number
  merchant?: string
  trans_num?: string
  save?: boolean
}

export interface ScoreResponse {
  trans_num: string
  cc_num: number
  trans_time: string
  amt: number
  category: string
  fraud_score: number
  anomaly_score: number
  risk_level: RiskLevel
  alert: boolean
  reasons: Reason[]
  features: Record<string, number>
  history_size: number
  saved: boolean
}

export interface CardResponse {
  card: { cc_num: number; lat: number; long: number; city: string; state: string }
  transactions: Transaction[]
}

export interface BudgetRow {
  budget: number
  alerts: number
  tp: number
  recall: number
  precision: number
  f1: number
  threshold: number
}

export interface EvalBlock {
  transactions: number
  fraud: number
  pr_auc: number
  roc_auc: number
  high: { tp: number; fp: number; fn: number; precision: number; recall: number; f1: number }
  by_level: Record<RiskLevel, { transactions: number; fraud: number }>
  budgets: BudgetRow[]
}

export interface ModelReport {
  system: {
    fraud_model: string
    anomaly_model: string
    alert_budget: number
    t_high: number
    budget_reached_target_recall: boolean
    target_recall: number
    medium_x: number
    t_anomaly: number
    medium_max_rate: number
    val_start: string
  }
  splits: Record<'train' | 'val' | 'test', { rows: number; fraud: number; start: string; end: string }>
  validation: EvalBlock & {
    medium_options: {
      x: number
      medium_alerts: number
      medium_rate: number
      fraud_in_medium: number
      combined_recall: number
      fraud_only_same_alerts_recall: number
      gain_vs_fraud_only: number
      within_cap: boolean
    }[]
  }
  test: EvalBlock & { combined_alerts: number; combined_tp: number; fraud_only_same_alerts_tp: number }
  feature_importance: Record<string, number>
}

/** Tên hiển thị của các trường request/query, dùng trong thông báo lỗi */
export const FIELD_LABELS: Record<string, string> = {
  cc_num: 'Số thẻ',
  trans_time: 'Thời điểm',
  amt: 'Số tiền',
  category: 'Loại dịch vụ',
  merch_lat: 'Vĩ độ merchant',
  merch_long: 'Kinh độ merchant',
  merchant: 'Merchant',
  trans_num: 'Mã giao dịch',
  save: 'Lưu vào lịch sử',
  limit: 'Số dòng',
  offset: 'Vị trí bắt đầu',
  level: 'Mức rủi ro',
  kind: 'Loại mẫu',
  n: 'Số mẫu',
}

/** Giải thích thêm khi giá trị nằm ngoài khoảng cho phép */
export const FIELD_HINTS: Record<string, string> = {
  merch_lat: 'Vĩ độ hợp lệ nằm trong khoảng -90 đến 90.',
  merch_long: 'Kinh độ hợp lệ nằm trong khoảng -180 đến 180.',
}

/** Lỗi từ API; `fields` gom thông báo theo tên trường (khi backend trả lỗi kiểm tra dữ liệu 422) */
export class ApiError extends Error {
  status: number
  fields: Record<string, string>

  constructor(message: string, status: number, fields: Record<string, string> = {}) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.fields = fields
  }
}

interface ValidationIssue {
  type: string
  loc: (string | number)[]
  msg: string
  input?: unknown
  ctx?: Record<string, unknown>
}

/** Chuyển một lỗi kiểm tra dữ liệu của FastAPI/Pydantic thành [tên trường, câu tiếng Việt] */
function describeIssue(e: ValidationIssue): [string, string] {
  const key = String([...e.loc].reverse().find((p) => typeof p === 'string' && !['body', 'query', 'path'].includes(p)) ?? '')
  const label = FIELD_LABELS[key] ?? (key || 'Dữ liệu gửi lên')
  const ctx = e.ctx ?? {}
  const raw = e.input == null || typeof e.input === 'object' ? '' : String(e.input)
  const got = raw ? ` (giá trị đã nhập: ${raw.length > 40 ? `${raw.slice(0, 40)}…` : raw})` : ''

  let text: string
  switch (e.type) {
    case 'missing':
      text = `${label} là bắt buộc, vui lòng nhập.`
      break
    case 'less_than_equal':
      text = `${label} phải nhỏ hơn hoặc bằng ${ctx.le}${got}.`
      break
    case 'less_than':
      text = `${label} phải nhỏ hơn ${ctx.lt}${got}.`
      break
    case 'greater_than_equal':
      text = `${label} phải lớn hơn hoặc bằng ${ctx.ge}${got}.`
      break
    case 'greater_than':
      text = `${label} phải lớn hơn ${ctx.gt}${got}.`
      break
    case 'float_parsing':
    case 'float_type':
    case 'finite_number':
      text = `${label} phải là một số${got}.`
      break
    case 'int_parsing':
    case 'int_type':
    case 'int_from_float':
      text = `${label} phải là số nguyên${got}.`
      break
    case 'datetime_parsing':
    case 'datetime_from_date_parsing':
    case 'datetime_type':
      text = `${label} không đúng định dạng ngày giờ${got}.`
      break
    case 'bool_parsing':
    case 'bool_type':
      text = `${label} chỉ nhận giá trị đúng/sai.`
      break
    case 'string_type':
      text = `${label} phải là chuỗi ký tự.`
      break
    case 'json_invalid':
      text = 'Dữ liệu gửi lên không phải JSON hợp lệ.'
      break
    default:
      text = `${label}: ${e.msg}${got}.`
  }
  const hint = FIELD_HINTS[key]
  return [key, hint && e.type.includes('than') ? `${text} ${hint}` : text]
}

async function toApiError(res: Response): Promise<ApiError> {
  let detail: unknown
  try {
    detail = (await res.json()).detail
  } catch {
    /* body không phải JSON (vd. 500 Internal Server Error) */
  }
  if (Array.isArray(detail)) {
    const fields: Record<string, string> = {}
    const lines = (detail as ValidationIssue[]).map((issue) => {
      const [key, text] = describeIssue(issue)
      if (key && !fields[key]) fields[key] = text
      return text
    })
    return new ApiError(lines.join('\n'), res.status, fields)
  }
  if (typeof detail === 'string' && detail) return new ApiError(detail, res.status)
  if (res.status >= 500) {
    return new ApiError(`Máy chủ gặp lỗi khi xử lý yêu cầu (mã ${res.status}). Vui lòng thử lại hoặc xem log của backend.`, res.status)
  }
  if (res.status === 404) return new ApiError('Không tìm thấy dữ liệu được yêu cầu.', res.status)
  return new ApiError(`Yêu cầu không thành công (mã ${res.status}${res.statusText ? ` ${res.statusText}` : ''}).`, res.status)
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response
  try {
    res = await fetch(`${API_URL}${path}`, {
      headers: { 'Content-Type': 'application/json' },
      ...init,
    })
  } catch {
    throw new ApiError(`Không kết nối được tới máy chủ API (${API_URL}). Hãy kiểm tra backend đã được khởi động chưa.`, 0)
  }
  if (!res.ok) throw await toApiError(res)
  return res.json() as Promise<T>
}

export const api = {
  categories: () => request<string[]>('/api/categories'),
  model: () => request<ModelReport>('/api/model'),
  score: (body: ScoreRequest) => request<ScoreResponse>('/api/score', { method: 'POST', body: JSON.stringify(body) }),
  card: (ccNum: number, limit = 15) => request<CardResponse>(`/api/cards/${ccNum}?limit=${limit}`),
  samples: (kind: 'fraud' | 'legit' | 'random', n = 1) => request<Transaction[]>(`/api/samples?kind=${kind}&n=${n}`),
  alerts: (level: RiskLevel | '', limit: number, offset: number) =>
    request<{ total: number; items: Transaction[] }>(
      `/api/alerts?limit=${limit}&offset=${offset}${level ? `&level=${level}` : ''}`,
    ),
}

export const pct = (x: number, digits = 1) => `${(x * 100).toFixed(digits)}%`
export const money = (x: number) => `$${x.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`

export const CATEGORY_VI: Record<string, string> = {
  entertainment: 'Giải trí',
  food_dining: 'Ăn uống',
  gas_transport: 'Xăng dầu, di chuyển',
  grocery_net: 'Tạp hóa online',
  grocery_pos: 'Tạp hóa tại cửa hàng',
  health_fitness: 'Sức khỏe, thể hình',
  home: 'Nhà cửa',
  kids_pets: 'Trẻ em, thú cưng',
  misc_net: 'Khác online',
  misc_pos: 'Khác tại cửa hàng',
  personal_care: 'Chăm sóc cá nhân',
  shopping_net: 'Mua sắm online',
  shopping_pos: 'Mua sắm tại cửa hàng',
  travel: 'Du lịch',
}

/** "Giải trí (entertainment)"; giữ nguyên mã nếu chưa có bản dịch */
export function categoryLabel(code: string): string {
  const vi = CATEGORY_VI[code]
  return vi ? `${vi} (${code})` : code
}

/** Tên đặc trưng one-hot loại dịch vụ (cat_xxx) → "Dịch vụ: Giải trí (entertainment)" */
export function featureDisplayName(feature: string, fallback = feature): string {
  return feature.startsWith('cat_') ? `Dịch vụ: ${categoryLabel(feature.slice(4))}` : fallback
}
