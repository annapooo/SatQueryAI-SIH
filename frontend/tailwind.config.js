/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        sat: {
          dark: '#0a0f1d',
          card: '#111827',
          border: '#1f2937',
          accent: '#38bdf8',
          emerald: '#10b981',
          purple: '#a855f7',
        }
      }
    },
  },
  plugins: [],
}
