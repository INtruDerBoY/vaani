const rawBase = import.meta.env.VITE_API_URL ?? (import.meta.env.DEV ? '' : 'https://vaani-4hod.onrender.com');
export const API_BASE = rawBase.replace(/\/+$/, '');

export function apiUrl(path) {
  return `${API_BASE}${path}`;
}
