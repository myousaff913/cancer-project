# UI/UX Design System

## Design Philosophy

The interface should feel clinical in clarity, not clinical in diagnosis. Use calm typography, restrained borders, clear hierarchy, and visible uncertainty. Every prediction or model score must be explained as an educational estimate, not a confirmed medical result.

## Color Palette

- Deep navy: `#102A43` for navigation, headings, and primary text.
- Medical teal: `#159E91` for primary actions and active accents.
- Light teal: `#42D6C5` for highlights and hover/focus accents.
- Clean white: `#FFFFFF` for content cards and backgrounds.
- Soft grey: `#F3F7FA` for panels and secondary surfaces.
- Alert red: `#E52552` for high-risk indicators and errors, never as a diagnosis.
- Borders: `#D8E3EA` for subtle structural separation.

Do not use bright gradients, heavy shadows, glassmorphism, or decorative backgrounds.

## Typography

Use a dependable sans-serif font available to Streamlit. Suggested hierarchy:

- Page title: 28-32 px, semibold.
- Section title: 20-22 px, semibold.
- Card title: 16-18 px, semibold.
- Body: 14-16 px.
- Labels: 13-14 px, medium.
- Metadata: 12-13 px.

Keep line length readable and letter spacing normal. Avoid oversized dashboard headings.

## Spacing

Use a 4 px base scale: 4, 8, 12, 16, 24, 32, 48 px. Use 24 px page gutters on desktop and 16 px on mobile. Card padding should be 16-20 px.

## Components

### Cards

- White background.
- 1 px `#E2E8F0` border.
- 8 px maximum radius.
- Minimal or no shadow.
- Cards should represent metrics or repeated information, not every page section.

### Buttons

- Primary: teal with white text.
- Secondary: white with slate border.
- Avoid icon-only controls unless familiar and tooltip-labeled.
- Provide clear loading and disabled states.

### Forms

- Group fields by demographics, smoking/exposure, health history, and lifestyle.
- Labels must match source column names and accepted values.
- Use number controls with explicit min/max and units.
- Use select controls for categorical values.
- Validate values before prediction.
- Show dataset ranges as context without implying clinical thresholds.

### Navigation

Use a clear Streamlit sidebar or multipage navigation with short names:

- Overview
- Risk Assessment
- Dataset Analytics
- Model Lab
- Explainable AI
- Batch Prediction
- History
- About

The active page should be visually obvious. Long descriptive page names should not be used in navigation.

## Dashboard Layout

Overview:

- Dataset status and model status.
- Class balance.
- Model summary metrics.
- Short limitations and methodology links.

Risk Assessment:

- Left or top form.
- Right or below result summary.
- Probability display with uncertainty and threshold context.
- Individual contribution panel.

Analytics:

- Filter controls.
- KPI strip.
- Interactive distributions and correlation chart.
- Data-quality summary.

Model Lab:

- Comparison table.
- Metric selector.
- ROC, PR, calibration, and confusion-matrix views.

## Charts

Use Plotly for interactive charts:

- Distribution histograms.
- Count plots.
- Correlation heatmap.
- ROC and PR curves.
- Confusion matrix.
- Model metric comparison.
- Feature importance.
- Individual contributions.

Charts use white or off-white backgrounds, muted accent colors, visible legends, and accessible labels. Avoid 3D charts and unnecessary animation.

## Animations and Motion

Use subtle transitions for page content and chart updates. No loading spinner that obscures validation. Avoid continuous motion. Respect `prefers-reduced-motion` where possible.

## Responsive Behavior

- Stack columns below roughly 760 px.
- Keep form controls full width on mobile.
- Limit chart aspect ratio loss.
- Tables should scroll horizontally rather than compress text unreadably.
- Metric cards should use stable grid tracks and avoid size shifting.

## Accessibility

- WCAG-conscious contrast for text and controls.
- Visible keyboard focus.
- Labels associated with every input.
- Meaningful table headers and chart titles.
- Do not communicate risk using color alone.
- Include text status labels such as estimated low or elevated likelihood.
- Use high-contrast error and warning states.
- Provide measurement units and tooltip definitions.

## Empty States

- State why data or a model is unavailable.
- Explain the next action.
- Never fabricate a metric or substitute a mock prediction.
- Offer a retry or model-training entry point if appropriate.

## Loading States

- Cache data and models.
- Show a scoped progress indicator for training or batch processing.
- Preserve the form while a result is loading.
- Do not retrain on every rerun.

## Error States

- Invalid input: identify the field and valid range/options.
- Missing model: explain incompatibility or absence and provide safe fallback guidance.
- Package/model incompatibility: disable that feature and preserve the rest of the app.
- Upload error: show row and column context without echoing sensitive patient values.
- No test metrics: do not render placeholder scores.

## Privacy and Copy

Use neutral, non-identifying result labels. Session history should contain a generated record ID, timestamp, feature summary or hashed/aggregated values, model version, and result. Do not display or store names, IDs, or free-text patient notes by default.

Every prediction result must include: "This is an educational estimate, not a medical diagnosis. Consult a qualified healthcare professional for medical guidance."
