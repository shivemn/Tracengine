import { Mode } from "./catalog";
export function Artwork({ mode }: { mode: Mode }) {
  return (
    <div className={"art " + mode} aria-hidden="true">
      <span className="paper script">
        <svg
          viewBox="0 0 80 90"
          fill="none"
          strokeWidth="3.6"
          strokeLinecap="round"
        >
          <rect width="80" height="90" rx="6" fill="#1e2b49" />
          <path
            stroke="#8396be"
            strokeWidth="4"
            strokeDasharray="0.1 7"
            d="M10 10h17"
          />
          <path stroke="#8497ff" d="M10 24h20m-20 41h12M19 56h20" />
          <path stroke="#f7b5ff" d="M37 24h20M27 45h20M10 75h18" />
          <path stroke="#66dece" d="M19 35h32m-2 21h15" />
          <path stroke="#fcb56b" d="M54 45h10M30 65h18M58 35h8" />
        </svg>
      </span>
      <span className="paper pdf">
        <svg viewBox="0 0 80 90" fill="none">
          <path fill="#e2e9f5" d="M56 0v18a5 5 0 0 0 5 5h19z" />
          <path
            stroke="#c5cfe2"
            strokeWidth="4"
            strokeLinecap="round"
            d="M10 18h29M10 32h56M10 42h50M10 52h55M10 62h32"
          />
          <rect x="9" y="67" width="43" height="20" rx="5" fill="#ff6259" />
          <text x="17" y="82" fill="white" fontSize="13" fontWeight="bold">
            PDF
          </text>
        </svg>
      </span>
      <span className="paper photo">
        <svg viewBox="0 0 152 119">
          <defs>
            <linearGradient id="sky" x2="0" y2="1">
              <stop stopColor="#2983f6" />
              <stop offset=".63" stopColor="#badfff" />
              <stop offset="1" stopColor="#ecf9ff" />
            </linearGradient>
            <linearGradient id="hill" x2=".7" y2="1">
              <stop stopColor="#b8ed83" />
              <stop offset=".65" stopColor="#4cb97f" />
              <stop offset="1" stopColor="#188c74" />
            </linearGradient>
          </defs>
          <rect width="152" height="119" fill="url(#sky)" />
          <circle cx="112" cy="29" r="13" fill="#fff9de" />
          <path
            fill="#ecf7ff"
            d="M0 34Q8 24 16 30 Q24 18 33 25 Q37 19 45 30L64 34zm93 15q6-7 13-6q8-7 21 0q6-6 14 0l11 6Z"
          />
          <path
            fill="#659ceb"
            d="M0 72L22 46L40 61L56 43L89 71L114 52L152 80V119H0Z"
          />
          <path
            fill="#3769c3"
            d="M0 97L43 44L56 51L74 27L115 83L139 55L152 67V110Z"
          />
          <path
            fill="#254898"
            d="M75 27L70 52L84 61L77 64L108 89L119 84ZM43 44L38 63L45 59L52 66L55 52Z"
          />
          <path
            fill="#f4fbff"
            d="M56 51L74 27L94 54L80 46L77 50L70 41L63 53L63 49L53 60L44 51L34 56L43 44ZM127 70L139 55L151 67L140 63L139 67L135 64Z"
          />
          <path fill="#a4dd83" d="M0 72 Q23 65 70 87 Q123 63 152 72V119H0Z" />
          <path fill="url(#hill)" d="M0 74 Q52 60 152 119H0Z" />
          <path fill="#148572" d="M0 119Q84 90 152 73V119Z" />
          <path fill="#095961" d="M0 119Q84 108 152 87V119Z" />
          {[6, 19, 26, 33, 37, 109, 118, 125, 134, 140, 150].map((x, i) => (
            <path
              key={x}
              transform={
                "translate(" +
                x +
                " " +
                (i < 5 ? 90 + i * 3 : 119 - i * 2) +
                ") scale(" +
                [1.1, 0.8, 0.45, 0.6, 0.35, 0.5, 0.9, 0.65, 1.4, 0.85, 1.75][
                  i
                ] +
                ")"
              }
              fill="#114c50"
              d="M0-28L-5-14H-3L-7-6H-4L-8 1H8L4-6H7L3-14H5Z"
            />
          ))}
        </svg>
      </span>
    </div>
  );
}
export function Waves() {
  return (
    <svg
      className="waves"
      preserveAspectRatio="none"
      viewBox="0 0 1440 680"
      aria-hidden="true"
    >
      {Array.from({ length: 29 }, (_, i) => (
        <path
          key={i}
          d={`M-40 ${214 + i * 8} C 185 ${210 + i * 2}, 223 ${540 + i * 6}, 564 ${462 + i * 3} S 1033 ${456 - i * 3}, 1190 ${381 + i * 4} S 1365 ${200 + i * 8}, 1490 ${180 + i * 8}`}
          stroke="currentColor"
          fill="none"
          strokeWidth=".9"
        />
      ))}
    </svg>
  );
}
