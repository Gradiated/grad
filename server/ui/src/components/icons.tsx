import type { SVGProps } from "react";

// A handful of 16px stroke icons, inline so the page needs no icon font.
const Svg = ({ children, ...rest }: SVGProps<SVGSVGElement>) => (
  <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth={1.5} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" {...rest}>
    {children}
  </svg>
);

export const IconRuns = () => (
  <Svg>
    <path d="M2 12.5 6 8l3 2.5L14 4" />
    <path d="M10.5 4H14v3.5" />
  </Svg>
);
/** A loop: a trainer runs ops a client sends, round and round. */
export const IconTrainers = () => (
  <Svg>
    <path d="M13 6.5A5 5 0 0 0 3.6 5.2M3 9.5a5 5 0 0 0 9.4 1.3" />
    <path d="M3.25 2.75v2.75H6M12.75 13.25V10.5H10" />
  </Svg>
);
export const IconDatasets = () => (
  <Svg>
    <ellipse cx="8" cy="3.75" rx="5.25" ry="1.75" />
    <path d="M2.75 3.75v8.5c0 .97 2.35 1.75 5.25 1.75s5.25-.78 5.25-1.75v-8.5" />
    <path d="M2.75 8c0 .97 2.35 1.75 5.25 1.75S13.25 8.97 13.25 8" />
  </Svg>
);
export const IconArtifacts = () => (
  <Svg>
    <path d="M8 1.75 13.5 4.75v6.5L8 14.25 2.5 11.25v-6.5L8 1.75Z" />
    <path d="M2.5 4.75 8 7.75l5.5-3M8 7.75v6.5" />
  </Svg>
);
export const IconEvals = () => (
  <Svg>
    <path d="M3 13.25V8.5M8 13.25V2.75M13 13.25V6" />
  </Svg>
);
export const IconUsage = () => (
  <Svg>
    <rect x="2" y="3" width="12" height="10" rx="2" />
    <path d="M2 6.5h12M5 10h2" />
  </Svg>
);
export const IconHealth = () => (
  <Svg>
    <path d="M1.5 8h3l1.5-3.5 3 7L10.5 8h4" />
  </Svg>
);
export const IconSearch = () => (
  <Svg>
    <circle cx="7" cy="7" r="4.25" />
    <path d="m10.25 10.25 3.25 3.25" />
  </Svg>
);
export const IconChevron = (p: SVGProps<SVGSVGElement>) => (
  <Svg {...p}>
    <path d="m6 3.5 4.5 4.5L6 12.5" />
  </Svg>
);
export const IconCopy = () => (
  <Svg>
    <rect x="5.25" y="5.25" width="8" height="8" rx="1.5" />
    <path d="M10.75 5.25V3.5a1 1 0 0 0-1-1H3.5a1 1 0 0 0-1 1v6.25a1 1 0 0 0 1 1h1.75" />
  </Svg>
);
export const IconCheck = () => (
  <Svg>
    <path d="m3 8.5 3 3 7-7" />
  </Svg>
);
export const IconDownload = () => (
  <Svg>
    <path d="M8 2.5v8M4.5 7 8 10.5 11.5 7M2.75 13.25h10.5" />
  </Svg>
);
export const IconAlert = () => (
  <Svg>
    <path d="M8 1.75 14.5 13.5h-13L8 1.75Z" />
    <path d="M8 6.25v3M8 11.25v.01" />
  </Svg>
);
export const IconInfo = () => (
  <Svg>
    <circle cx="8" cy="8" r="6.25" />
    <path d="M8 7.25v4M8 4.75v.01" />
  </Svg>
);
export const IconStop = () => (
  <Svg>
    <rect x="3.5" y="3.5" width="9" height="9" rx="1.5" />
  </Svg>
);
export const IconPlay = () => (
  <Svg>
    <path d="M4.5 3v10L13 8 4.5 3Z" />
  </Svg>
);
export const IconRefresh = () => (
  <Svg>
    <path d="M13.25 8a5.25 5.25 0 1 1-1.54-3.71" />
    <path d="M13.25 2.5v3h-3" />
  </Svg>
);
export const IconLogout = () => (
  <Svg>
    <path d="M6 2.75H3.75a1 1 0 0 0-1 1v8.5a1 1 0 0 0 1 1H6M10.5 11 13.5 8l-3-3M13.5 8H6" />
  </Svg>
);
export const IconCpu = () => (
  <Svg>
    <rect x="3.5" y="3.5" width="9" height="9" rx="1.5" />
    <path d="M6 1.5v2M10 1.5v2M6 12.5v2M10 12.5v2M1.5 6h2M1.5 10h2M12.5 6h2M12.5 10h2" />
  </Svg>
);
export const IconImport = () => (
  <Svg>
    <path d="M8 1.75v7.5M5 6.5l3 3 3-3" />
    <path d="M2.5 10.5v1.75a1 1 0 0 0 1 1h9a1 1 0 0 0 1-1V10.5" />
  </Svg>
);
export const IconSun = () => (
  <Svg>
    <circle cx="8" cy="8" r="2.75" />
    <path d="M8 1.75v1.5M8 12.75v1.5M1.75 8h1.5M12.75 8h1.5M3.6 3.6l1.06 1.06M11.34 11.34l1.06 1.06M3.6 12.4l1.06-1.06M11.34 4.66l1.06-1.06" />
  </Svg>
);
export const IconMoon = () => (
  <Svg>
    <path d="M13.25 9.6A5.5 5.5 0 0 1 6.4 2.75a5.5 5.5 0 1 0 6.85 6.85Z" />
  </Svg>
);
export const IconInbox = () => (
  <Svg>
    <path d="M2 9.5 3.75 3.5h8.5L14 9.5v3a1 1 0 0 1-1 1H3a1 1 0 0 1-1-1v-3Z" />
    <path d="M2 9.5h3.5l1 1.5h3l1-1.5H14" />
  </Svg>
);
export const IconPlayground = () => (
  <Svg>
    <path d="M2.5 3.75A1.75 1.75 0 0 1 4.25 2h7.5a1.75 1.75 0 0 1 1.75 1.75v5.5A1.75 1.75 0 0 1 11.75 11H6.5L3.25 13.75V11h-.75V3.75Z" />
    <path d="M5.75 5.75h4.5M5.75 8h3" />
  </Svg>
);
export const IconLink = () => (
  <Svg>
    <path d="M6.75 9.25 9.25 6.75" />
    <path d="M8.5 11.25 7.25 12.5a2.5 2.5 0 0 1-3.54-3.54L5 7.75" />
    <path d="M7.5 4.75 8.75 3.5a2.5 2.5 0 0 1 3.54 3.54L11 8.25" />
  </Svg>
);
export const IconEdit = () => (
  <Svg>
    <path d="M11 2.75 13.25 5 6 12.25 3.25 12.75l.5-2.75L11 2.75Z" />
  </Svg>
);
export const IconPaperclip = () => (
  <Svg>
    <path d="m12.25 7.5-5.3 5.3a3 3 0 0 1-4.24-4.24l6.36-6.36a2 2 0 0 1 2.83 2.83L5.54 11.4a1 1 0 0 1-1.41-1.41l5.3-5.3" />
  </Svg>
);
export const IconClose = () => (
  <Svg>
    <path d="m4 4 8 8M12 4l-8 8" />
  </Svg>
);
export const IconSettings = () => (
  <Svg>
    <circle cx="8" cy="8" r="2.25" />
    <path d="M8 1.75v1.5M8 12.75v1.5M1.75 8h1.5M12.75 8h1.5M3.6 3.6l1.06 1.06M11.34 11.34l1.06 1.06M3.6 12.4l1.06-1.06M11.34 4.66l1.06-1.06" />
  </Svg>
);
export const IconKey = () => (
  <Svg>
    <circle cx="5.5" cy="8" r="3" />
    <path d="M8.5 8h5.75M12 8v2.25M14.25 8v1.75" />
  </Svg>
);
export const IconPlus = () => (
  <Svg>
    <path d="M8 3.25v9.5M3.25 8h9.5" />
  </Svg>
);
export const IconTrash = () => (
  <Svg>
    <path d="M3 4.5h10M6 4.5V3a1 1 0 0 1 1-1h2a1 1 0 0 1 1 1v1.5M4.25 4.5l.6 8.5a1 1 0 0 0 1 .93h4.3a1 1 0 0 0 1-.93l.6-8.5" />
  </Svg>
);
export const IconRocket = () => (
  <Svg>
    <path d="M9.5 6.5 13.75 2.25c.25 2.75-.75 5.25-2.75 7.25L8.75 11.75 4.25 7.25 6.5 5c2-2 4.5-3 7.25-2.75" />
    <path d="M5.75 8.75 3.5 9l-1 2.25 2.25-1 .25-2.25" />
    <path d="M7.25 10.25 7 12.5l-2.25 1 1-2.25" />
  </Svg>
);

/** The GRAD wordmark (docs/assets/grad-wordmark.svg) in currentColor so it adapts to light and dark themes. */
export const Wordmark = ({ className = "wordmark" }: { className?: string }) => (
  <svg className={className} viewBox="0 0 1149 273" role="img" aria-label="GRAD">
    <g fill="currentColor">
      <path d="M79.5 0H264.2V79.5H79.5V193.2H124.7L198.4 121.1H264.2V190.5L179.2 273H79.5V211.2H0V79.5Z" />
      <path
        fillRule="evenodd"
        d="M304.9 0H493.7L560.1 78.5V133.7H498.7L560.1 194.7V273H507.3L438.5 194.6H387.5V273H304.9Z M387.5 133.7H498.7L449.6 78.3H387.5Z"
      />
      <path
        fillRule="evenodd"
        d="M672.9 0H796.7V78.3H853.5V273H770.7V194.2H682.3V273H599.6V78.7Z M682.3 133.1H770.7V78.3H682.3Z"
      />
      <path
        fillRule="evenodd"
        d="M894.5 0H1075.9L1149 78.4V194.6L1075.9 273H894.5Z M977.3 194.6H1066.2V78.4H977.3Z"
      />
    </g>
  </svg>
);
