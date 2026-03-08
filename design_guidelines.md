# Design Guidelines: ComfyUI Morpheus Node Configurator

## Design Approach
**System-Based Approach**: Material Design with developer tool influences (VS Code, GitHub)
- Rationale: Information-dense technical application requiring clarity, scanability, and professional developer aesthetics
- Secondary influences: GitHub Primer for code-focused components

## Core Design Principles
1. **Technical Clarity**: Prioritize readability of code, parameters, and configurations
2. **Hierarchical Information**: Clear visual separation between sections and nested data
3. **Developer Familiarity**: Use patterns from VS Code, GitHub, and modern dev tools
4. **Functional Efficiency**: Minimize friction in configuration and testing workflows

## Typography

**Font Families**:
- Interface/UI: Inter or Roboto (system font)
- Code/Technical: JetBrains Mono or Fira Code (monospace with ligatures)

**Type Scale**:
- Page Headers: text-2xl font-semibold
- Section Headers: text-lg font-medium
- Body/Labels: text-sm font-normal
- Code Snippets: text-xs font-mono
- Helper Text: text-xs text-gray-600

## Layout System

**Spacing Primitives**: Tailwind units of 2, 4, 6, 8, 12, 16
- Component padding: p-4 to p-6
- Section spacing: mb-8 to mb-12
- Form fields: space-y-4
- Card padding: p-6

**Grid Structure**:
- Main layout: Two-column (sidebar + main) on desktop
- Sidebar: w-64 (file tree, navigation)
- Main content: flex-1 with max-w-6xl container
- Mobile: Single column stack

## Component Library

### Navigation & Structure
- **Sidebar Navigation**: Fixed left panel with file tree and section links
- **Tab System**: For switching between configuration sections (Models, Aspect Ratio, Resolution, Testing)
- **Breadcrumbs**: Show current configuration path

### Forms & Inputs
- **Dropdowns**: For model selection, aspect ratio, resolution
- **Text Inputs**: API key, prompts (with monospace font for technical inputs)
- **Toggles**: Boolean configuration options
- **Sliders**: Numeric parameters with value display
- **Code Inputs**: Textarea with syntax highlighting for custom prompts

### Data Display
- **File Tree**: Expandable/collapsible folder structure with icons
- **Code Blocks**: Syntax-highlighted with copy button (light theme: VS Code Light, material syntax)
- **Diff Viewer**: Side-by-side comparison with line numbers, additions/deletions highlighted
- **Parameter Cards**: Grouped configuration options with clear labels and help text
- **Status Indicators**: Success/error badges for API tests

### Interactive Elements
- **Primary Actions**: "Generate Code", "Test API", "Download Package"
- **Secondary Actions**: "Copy", "Reset", "Preview"
- **Action Buttons**: Consistent height (h-10), rounded corners (rounded-md)

### Overlays
- **Modals**: For API testing results, error details
- **Tooltips**: Technical help on hover for complex parameters
- **Toast Notifications**: Success/error feedback

## Page Structure

**Main Sections** (vertical layout):

1. **Header Bar** (h-16)
   - Logo/Title: "Morpheus Node Configurator"
   - Quick actions: Export, Documentation link

2. **Configuration Panel** (scrollable)
   - **Model Configuration**: Dropdown + parameter cards
   - **Aspect Ratio Configurator**: Visual grid of 10 ratio options with dimensions preview
   - **Resolution Selector**: 1K/2K/4K radio buttons with calculated size display
   - **Logging Options**: Checkboxes for log levels and output format

3. **Code Preview Panel** (split view)
   - **Current vs Optimized**: Side-by-side diff with syntax highlighting
   - **File Tabs**: Switch between __init__.py, nodes.py, gemini_api.py, requirements.txt

4. **Testing Section**
   - **API Tester**: Form with prompt input, parameter display, "Test" button
   - **Results Display**: Image preview or text output with request/response logs

5. **Export Section**
   - **Folder Structure Preview**: Tree view of generated files
   - **Download Button**: Generate ZIP with proper ComfyUI structure

## Visual Treatment Principles

**Containers**:
- Cards: border with subtle shadow, rounded-lg
- Panels: border-l-4 accent for section separation
- Code blocks: bg-gray-50 with border

**Information Density**:
- Compact but scannable spacing
- Group related parameters in bordered sections
- Use subtle dividers (border-t) between major sections

**Visual Hierarchy**:
- Section headers with bottom border
- Nested content with left indent (pl-4)
- Helper text in muted color beneath inputs

**Developer UX**:
- Clear labels for all technical parameters
- Inline documentation/examples
- Validation feedback on configuration
- Copy-to-clipboard on all code blocks