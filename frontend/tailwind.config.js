/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        pose: {
          bg: '#09090f',
          card: '#12121e',
          border: '#25253c',
          purple: '#9333ea',
          purpleLight: '#a855f7',
          purpleGlow: '#c084fc',
        },
      },
    },
  },
  plugins: [],
}
