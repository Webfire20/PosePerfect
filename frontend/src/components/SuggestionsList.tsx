import { CheckCircle2, Sparkles } from 'lucide-react'

interface SuggestionsListProps {
  suggestions: string[]
}

export default function SuggestionsList({ suggestions }: SuggestionsListProps) {
  return (
    <div className="space-y-2.5">
      <h4 className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-purple-300">
        <Sparkles className="h-3.5 w-3.5" />
        ML Improvement Suggestions
      </h4>
      <ul className="space-y-2">
        {suggestions.map((item, idx) => (
          <li
            key={idx}
            className="flex items-start gap-2.5 rounded-xl border border-pose-border/80 bg-[#0d0d17] p-3 text-sm text-slate-200"
          >
            <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-purple-400" />
            <span>{item}</span>
          </li>
        ))}
      </ul>
    </div>
  )
}
