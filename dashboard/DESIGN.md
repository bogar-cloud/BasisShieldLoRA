# Command Center design system

Design-only references: [UI/UX Pro Max](https://github.com/nextlevelbuilder/ui-ux-pro-max-skill) and [Frontend Design](https://github.com/anthropics/skills/tree/main/skills/frontend-design). We used the former's security-operations dashboard search for the toolbar/table/detail workflow, keyboard support and responsive layout, and the latter for a composition driven by the application's actual job. Neither package is a runtime dependency.

The masthead uses a matte paper-and-ink instrument strip with a custom block mark, ruled readouts and one square action. It intentionally keeps the generic badge row out of the dark work area.

The dominant interaction is investigating one request: compose, select the event, see where the pipeline spent time, and replay if its draft is still available. Avoid a marketing hero, interchangeable metric grids and decorative security theater. The selected request's horizontal four-phase trace is the signature visual. It connects the playground to integrity and hardware beneath it. The security journal is separate from the dialogue, not a second chat history.

```
[ monogram / Command Center                       device · stream / self-check ]
[ title + current mode                        integrity verdict + short digest ]
[ TTFT         ] [ throughput     ] [ VRAM             ] [ recent requests     ]
[ Playground + one-turn output, wide      ] [ Selected request trace + pulse   ]
[ editor, explicit role, ctrl + enter     ] [ policy select + alarm + mute     ]
[ filterable request journal and export                                        ]
```

- Graphite `#09090B` base, `#121216` raised panels, `#282832` borders, `#F3F4F7` text, `#65E6AF` verified/active, `#FF7888` blocked. Muted text still readable. Device and integrity labels always carry text, not color alone.
- Human-readable system sans for UI copy; JetBrains Mono or local monospace fallback for numeric metrics, hashes and phase labels. Dense but not tiny; keep entered copy readable and use tabular numbers.
- Thin Bento borders, SVG line icons, left aligned composition, touch targets of about 44px, visible focus, one-column mobile, no horizontal overflow. Only a new alert pulse, meaningful status changes and short number updates animate; respect reduced motion. Audio is off until explicitly enabled.
- Never confuse a demo mock, device-wide memory samples, estimated model/KV allocation, or a cached manifest status with a measured per-request value. Show unavailable values as “Not measured”.
- Never render model or user content as HTML. Durable audit events, SSE and exported JSONL do not contain prompt/output text. Trigger highlighting is browser-local for the active prompt; replay is temporary and clearly distinguished from export.
