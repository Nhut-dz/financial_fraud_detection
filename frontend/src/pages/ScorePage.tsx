import { useEffect, useState } from 'react'
import type { FormEvent } from 'react'
import { ApiError, FIELD_HINTS, FIELD_LABELS, api, categoryLabel, money, pct } from '../api'
import type { CardResponse, ModelReport, ScoreResponse, Transaction } from '../api'
import { ErrorBox, Label, ReasonList, RiskBadge, ScoreBar } from '../components'

interface FormState {
  cc_num: string
  trans_time: string
  amt: string
  category: string
  merch_lat: string
  merch_long: string
  merchant: string
  trans_num: string
  save: boolean
}

const EMPTY: FormState = {
  cc_num: '', trans_time: '', amt: '', category: '', merch_lat: '', merch_long: '', merchant: '', trans_num: '', save: false,
}

type FieldErrors = Partial<Record<keyof FormState, string>>

/** Khoảng giá trị hợp lệ, khớp với ràng buộc của backend (TransactionRequest) */
const RANGES = {
  merch_lat: { min: -90, max: 90 },
  merch_long: { min: -180, max: 180 },
} as const

/** Kiểm tra form trước khi gửi, trả về thông báo tiếng Việt cho từng ô sai */
function validateForm(form: FormState): FieldErrors {
  const errors: FieldErrors = {}
  const cc = form.cc_num.trim()
  if (!cc) errors.cc_num = 'Vui lòng nhập số thẻ.'
  else if (!/^\d+$/.test(cc)) errors.cc_num = 'Số thẻ chỉ được gồm các chữ số (0–9).'

  const amt = form.amt.trim()
  if (!amt) errors.amt = 'Vui lòng nhập số tiền.'
  else if (!Number.isFinite(Number(amt))) errors.amt = 'Số tiền phải là một số.'
  else if (Number(amt) <= 0) errors.amt = 'Số tiền phải lớn hơn 0.'

  if (!form.category) errors.category = 'Vui lòng chọn loại dịch vụ.'

  for (const key of ['merch_lat', 'merch_long'] as const) {
    const { min, max } = RANGES[key]
    const label = FIELD_LABELS[key]
    const raw = form[key].trim()
    const value = Number(raw)
    if (!raw) errors[key] = `Vui lòng nhập ${label.toLowerCase()}.`
    else if (!Number.isFinite(value)) errors[key] = `${label} phải là một số.`
    else if (value < min || value > max) errors[key] = `${label} ${raw} nằm ngoài khoảng cho phép. ${FIELD_HINTS[key]}`
  }
  return errors
}

const KEY_FEATURES: [string, string][] = [
  ['amt_ratio_card_mean', 'Số tiền / trung bình của thẻ'],
  ['amt_zscore_card', 'Độ lệch số tiền (z)'],
  ['amt_sum_24h', 'Tổng tiền 24h trước'],
  ['n_tx_1h', 'Số giao dịch 1h trước'],
  ['n_tx_24h', 'Số giao dịch 24h trước'],
  ['hours_since_prev', 'Số giờ từ giao dịch trước'],
  ['is_night', 'Giao dịch ban đêm'],
  ['dist_home_merch_km', 'Khoảng cách nhà → merchant (km)'],
  ['speed_kmh', 'Tốc độ di chuyển (km/h)'],
]

export default function ScorePage({ categories, report }: { categories: string[]; report: ModelReport | null }) {
  const [form, setForm] = useState<FormState>(EMPTY)
  const [sample, setSample] = useState<Transaction | null>(null)
  const [result, setResult] = useState<ScoreResponse | null>(null)
  const [card, setCard] = useState<CardResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [fieldErrors, setFieldErrors] = useState<FieldErrors>({})

  const set = (k: keyof FormState, v: string | boolean) => {
    setForm((f) => ({ ...f, [k]: v }))
    // Người dùng đang sửa ô này: bỏ thông báo lỗi cũ của nó
    setFieldErrors((errs) => {
      if (!errs[k]) return errs
      const rest = { ...errs }
      delete rest[k]
      return rest
    })
  }

  const fieldError = (k: keyof FormState) =>
    fieldErrors[k] ? <span className="field-error" role="alert">{fieldErrors[k]}</span> : null

  useEffect(() => {
    loadSample('fraud')
  }, [])

  async function loadSample(kind: 'fraud' | 'legit' | 'random') {
    setError(null)
    setFieldErrors({})
    try {
      const [tx] = await api.samples(kind, 1)
      setSample(tx)
      setResult(null)
      setForm({
        cc_num: String(tx.cc_num),
        trans_time: tx.trans_time.replace(' ', 'T'),
        amt: String(tx.amt),
        category: tx.category,
        merch_lat: String(tx.merch_lat),
        merch_long: String(tx.merch_long),
        merchant: tx.merchant ?? '',
        trans_num: tx.trans_num,
        save: false,
      })
      setCard(await api.card(tx.cc_num))
    } catch (e) {
      setError((e as Error).message)
    }
  }

  function newTransaction() {
    // Giữ thẻ, xóa thời gian và mã giao dịch: API sẽ đặt thời điểm ngay sau giao dịch gần nhất của thẻ
    setSample(null)
    setResult(null)
    setForm((f) => ({ ...f, trans_time: '', trans_num: '', merchant: '' }))
  }

  async function submit(e: FormEvent) {
    e.preventDefault()
    setError(null)
    const errors = validateForm(form)
    setFieldErrors(errors)
    if (Object.keys(errors).length > 0) {
      setError('Thông tin giao dịch chưa hợp lệ, vui lòng sửa các ô được đánh dấu đỏ.')
      return
    }
    setLoading(true)
    try {
      const res = await api.score({
        cc_num: Number(form.cc_num),
        trans_time: form.trans_time || undefined,
        amt: Number(form.amt),
        category: form.category,
        merch_lat: Number(form.merch_lat),
        merch_long: Number(form.merch_long),
        merchant: form.merchant || undefined,
        trans_num: form.trans_num || undefined,
        save: form.save,
      })
      setResult(res)
      setCard(await api.card(res.cc_num))
    } catch (e) {
      // Lỗi kiểm tra dữ liệu từ backend: đánh dấu ô tương ứng nếu ô đó có trên form
      const serverFields = e instanceof ApiError ? e.fields : {}
      const onForm = Object.fromEntries(Object.entries(serverFields).filter(([k]) => k in EMPTY)) as FieldErrors
      setFieldErrors(onForm)
      setError((e as Error).message)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="grid-2">
      <section className="panel">
        <h2>Giao dịch cần chấm điểm</h2>
        <div className="row gap">
          <button type="button" onClick={() => loadSample('fraud')}>Mẫu gian lận (test)</button>
          <button type="button" onClick={() => loadSample('legit')}>Mẫu hợp lệ (test)</button>
          <button type="button" className="ghost" onClick={newTransaction}>Giao dịch mới cho thẻ này</button>
        </div>
        {sample && (
          <p className="muted small">
            Đang chấm lại giao dịch <code>{sample.trans_num.slice(0, 12)}…</code> trong tập test. Nhãn thật: <Label isFraud={sample.is_fraud} />
          </p>
        )}
        <form onSubmit={submit} className="form" noValidate>
          <label>Số thẻ (cc_num)
            <input required inputMode="numeric" aria-invalid={!!fieldErrors.cc_num} value={form.cc_num} onChange={(e) => set('cc_num', e.target.value)} />
            {fieldError('cc_num')}
          </label>
          <label>Thời điểm
            <input type="datetime-local" step="1" value={form.trans_time} onChange={(e) => set('trans_time', e.target.value)} />
            <span className="muted small">Để trống: ngay sau giao dịch gần nhất của thẻ</span>
          </label>
          <label>Số tiền (USD)
            <input required type="number" step="0.01" min="0.01" aria-invalid={!!fieldErrors.amt} value={form.amt} onChange={(e) => set('amt', e.target.value)} />
            {fieldError('amt')}
          </label>
          <label>Loại dịch vụ
            <select required aria-invalid={!!fieldErrors.category} value={form.category} onChange={(e) => set('category', e.target.value)}>
              <option value="" disabled>Chọn…</option>
              {categories.map((c) => <option key={c} value={c}>{categoryLabel(c)}</option>)}
            </select>
            {fieldError('category')}
          </label>
          <label>Vĩ độ merchant
            <input required type="number" step="any" min={RANGES.merch_lat.min} max={RANGES.merch_lat.max}
              aria-invalid={!!fieldErrors.merch_lat} value={form.merch_lat} onChange={(e) => set('merch_lat', e.target.value)} />
            {fieldError('merch_lat') ?? <span className="muted small">Từ -90 đến 90</span>}
          </label>
          <label>Kinh độ merchant
            <input required type="number" step="any" min={RANGES.merch_long.min} max={RANGES.merch_long.max}
              aria-invalid={!!fieldErrors.merch_long} value={form.merch_long} onChange={(e) => set('merch_long', e.target.value)} />
            {fieldError('merch_long') ?? <span className="muted small">Từ -180 đến 180</span>}
          </label>
          <label className="full">Merchant<input value={form.merchant} onChange={(e) => set('merchant', e.target.value)} /></label>
          <label className="check full">
            <input type="checkbox" checked={form.save} onChange={(e) => set('save', e.target.checked)} />
            Lưu giao dịch vào lịch sử sau khi chấm
          </label>
          <button type="submit" className="primary full" disabled={loading}>{loading ? 'Đang chấm…' : 'Chấm điểm'}</button>
        </form>
        <ErrorBox error={error} />
      </section>

      <section className="panel">
        <h2>Kết quả</h2>
        {!result && <p className="muted">Bấm “Chấm điểm” để xem kết quả.</p>}
        {result && (
          <>
            <div className="row between">
              <RiskBadge level={result.risk_level} long />
              <span className="muted small">{result.history_size} giao dịch trước đó của thẻ</span>
            </div>
            <ScoreBar label="Điểm nghi vấn gian lận (XGBoost)" value={result.fraud_score} threshold={report?.system.t_high}
              hint={report ? `High khi ≥ ${pct(report.system.t_high, 2)} (ngân sách cảnh báo ${pct(report.system.alert_budget)})` : undefined} />
            <ScoreBar label="Mức bất thường (Isolation Forest, phân vị so với train)" value={result.anomaly_score} threshold={report?.system.t_anomaly}
              hint={report ? `Medium khi ≥ ${pct(report.system.t_anomaly)} và không thuộc High` : undefined} />
            <h3>Lý do</h3>
            <ReasonList reasons={result.reasons} />
            <h3>Đặc trưng chính</h3>
            <table className="table compact">
              <tbody>
                {KEY_FEATURES.map(([k, label]) => (
                  <tr key={k}><td>{label}</td><td className="num">{result.features[k]?.toLocaleString('en-US', { maximumFractionDigits: 2 })}</td></tr>
                ))}
              </tbody>
            </table>
            {result.saved && <p className="muted small">Đã lưu vào lịch sử (mã {result.trans_num.slice(0, 12)}…).</p>}
          </>
        )}
      </section>

      {card && (
        <section className="panel span-2">
          <h2>Lịch sử gần nhất của thẻ {card.card.cc_num} <span className="muted small">({card.card.city}, {card.card.state})</span></h2>
          <div className="table-wrap">
            <table className="table">
              <thead>
                <tr><th>Thời điểm</th><th>Số tiền</th><th>Loại dịch vụ</th><th>Nguồn</th><th>Mức rủi ro</th><th>Nhãn thật</th></tr>
              </thead>
              <tbody>
                {card.transactions.map((t) => (
                  <tr key={t.trans_num}>
                    <td>{t.trans_time}</td>
                    <td className="num">{money(t.amt)}</td>
                    <td>{categoryLabel(t.category)}</td>
                    <td>{t.source}</td>
                    <td><RiskBadge level={t.risk_level} /></td>
                    <td><Label isFraud={t.is_fraud} /></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  )
}
