// API 基址：门户部署时页面在 /quantlab/ 下，计算接口走 /quant-api；
// 独立运行时（Flask 直接托管 dist）走 /api。
const API_BASE = location.pathname.startsWith('/quantlab/') ? '/quant-api' : '/api'

export function apiUrl(path) {
  return API_BASE + path
}
