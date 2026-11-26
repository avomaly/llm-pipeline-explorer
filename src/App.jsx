import React, { useState, useEffect } from 'react'
import HeaderPromptBar from './components/HeaderPromptBar'
import Sidebar from './components/Sidebar'
import ModelInfoModal from './components/ModelInfoModal'
import PipelineTracerModal from './components/PipelineTracerModal'

// Stage Components
import Stage1Tokenizer from './components/Stage1Tokenizer'
import Stage2Embeddings from './components/Stage2Embeddings'
import Stage3Semantic3D from './components/Stage3Semantic3D'
import Stage4Positional from './components/Stage4Positional'
import Stage5Attention from './components/Stage5Attention'
import Stage6NextToken from './components/Stage6NextToken'
import Stage7Retrieval from './components/Stage7Retrieval'
import Stage8Summary from './components/Stage8Summary'
import Stage9Quiz from './components/Stage9Quiz'

import { fetchConfig, fetchModelInfo, checkHealth } from './api/client'
import { AlertCircle, RefreshCw } from 'lucide-react'

export default function App() {
  // Global State
  const [config, setConfig] = useState(null)
  const [activeModel, setActiveModel] = useState('distilgpt2')
  const [modelInfo, setModelInfo] = useState(null)
  const [modelInfoLoading, setModelInfoLoading] = useState(false)
  const [activeStage, setActiveStage] = useState(1)
  const [visitedStages, setVisitedStages] = useState(() => {
    try {
      const saved = localStorage.getItem('llm_visited_stages')
      return saved ? JSON.parse(saved) : [1]
    } catch {
      return [1]
    }
  })

  // Global Active Prompt
  const [activePrompt, setActivePrompt] = useState(
    'The quick brown fox jumps over the lazy dog.'
  )

  // Theme & Layout
  const [theme, setTheme] = useState(() => {
    return localStorage.getItem('llm_theme') || 'dark'
  })
  const [isModelInfoOpen, setIsModelInfoOpen] = useState(false)
  const [isPipelineTraceOpen, setIsPipelineTraceOpen] = useState(false)
  const [isSidebarMobileOpen, setIsSidebarMobileOpen] = useState(false)
  const [backendOnline, setBackendOnline] = useState(true)
  const [initialLoading, setInitialLoading] = useState(true)

  // Theme effect
  useEffect(() => {
    if (theme === 'light') {
      document.documentElement.classList.add('light')
      document.documentElement.classList.remove('dark')
    } else {
      document.documentElement.classList.add('dark')
      document.documentElement.classList.remove('light')
    }
    localStorage.setItem('llm_theme', theme)
  }, [theme])

  // Track visited stages
  useEffect(() => {
    setVisitedStages((prev) => {
      if (!prev.includes(activeStage)) {
        const next = [...prev, activeStage]
        localStorage.setItem('llm_visited_stages', JSON.stringify(next))
        return next
      }
      return prev
    })
  }, [activeStage])

  // Load Config & Health
  useEffect(() => {
    const initApp = async () => {
      setInitialLoading(true)
      try {
        const isHealthy = await checkHealth()
        setBackendOnline(isHealthy)
        if (isHealthy) {
          const cfg = await fetchConfig()
          setConfig(cfg)
          loadModelInfo(activeModel)
        }
      } catch (err) {
        console.error('Initialization error:', err)
        setBackendOnline(false)
      } finally {
        setInitialLoading(false)
      }
    }

    initApp()

    // Periodic health check every 15 seconds
    const interval = setInterval(async () => {
      const ok = await checkHealth()
      setBackendOnline(ok)
    }, 15000)

    return () => clearInterval(interval)
  }, [])

  // Load Model Info when active model changes
  const loadModelInfo = async (mId) => {
    setModelInfoLoading(true)
    try {
      const info = await fetchModelInfo(mId)
      setModelInfo(info)
    } catch (err) {
      console.error('Failed to load model info:', err)
    } finally {
      setModelInfoLoading(false)
    }
  }

  const handleModelChange = (newModel) => {
    setActiveModel(newModel)
    loadModelInfo(newModel)
  }

  const toggleTheme = () => {
    setTheme((prev) => (prev === 'dark' ? 'light' : 'dark'))
  }

  return (
    <div className="min-h-screen flex flex-col transition-colors">
      {/* Header & Global Active Prompt Bar */}
      <HeaderPromptBar
        activePrompt={activePrompt}
        onPromptChange={setActivePrompt}
        activeModel={activeModel}
        onModelChange={handleModelChange}
        availableModels={config?.available_models}
        onOpenModelInfo={() => setIsModelInfoOpen(true)}
        theme={theme}
        onToggleTheme={toggleTheme}
        onOpenPipelineTrace={() => setIsPipelineTraceOpen(true)}
        backendOnline={backendOnline}
        onToggleSidebarMobile={() => setIsSidebarMobileOpen(!isSidebarMobileOpen)}
      />

      {/* Backend Offline Banner */}
      {!backendOnline && (
        <div className="bg-rose-500/15 border-b border-rose-500/30 px-6 py-2.5 flex items-center justify-between text-xs text-rose-300">
          <div className="flex items-center gap-2">
            <AlertCircle size={16} className="text-rose-400" />
            <span>
              <strong>FastAPI Backend Offline:</strong> AI models require the local Python server running at <code>http://localhost:8000</code>.
            </span>
          </div>
          <button
            onClick={async () => {
              const ok = await checkHealth()
              setBackendOnline(ok)
              if (ok) loadModelInfo(activeModel)
            }}
            className="flex items-center gap-1.5 px-3 py-1 rounded bg-rose-600 hover:bg-rose-500 text-white font-semibold transition-colors"
          >
            <RefreshCw size={12} />
            <span>Retry Connection</span>
          </button>
        </div>
      )}

      {/* Main Content Area */}
      <div className="flex-1 flex">
        {/* Collapsible Sidebar */}
        <Sidebar
          activeStage={activeStage}
          onSelectStage={setActiveStage}
          visitedStages={visitedStages}
          isOpenMobile={isSidebarMobileOpen}
          onCloseMobile={() => setIsSidebarMobileOpen(false)}
          modelInfo={modelInfo}
        />

        {/* Dynamic Stage Viewport */}
        <main className="flex-1 p-4 md:p-8 max-w-7xl mx-auto w-full overflow-y-auto">
          {initialLoading ? (
            <div className="space-y-4 animate-fadeIn">
              <div className="h-10 w-2/3 skeleton-pulse" />
              <div className="h-28 skeleton-pulse" />
              <div className="h-64 skeleton-pulse" />
            </div>
          ) : (
            <>
              {activeStage === 1 && (
                <Stage1Tokenizer
                  activeModel={activeModel}
                  sampleTexts={config?.sample_texts}
                  bpePresets={config?.bpe_presets}
                  activePrompt={activePrompt}
                />
              )}

              {activeStage === 2 && (
                <Stage2Embeddings
                  activeModel={activeModel}
                  sampleTexts={config?.sample_texts}
                  activePrompt={activePrompt}
                />
              )}

              {activeStage === 3 && (
                <Stage3Semantic3D
                  activeModel={activeModel}
                  presetClusters={config?.preset_clusters}
                  activePrompt={activePrompt}
                />
              )}

              {activeStage === 4 && (
                <Stage4Positional
                  activeModel={activeModel}
                  activePrompt={activePrompt}
                />
              )}

              {activeStage === 5 && (
                <Stage5Attention
                  activeModel={activeModel}
                  activePrompt={activePrompt}
                />
              )}

              {activeStage === 6 && (
                <Stage6NextToken
                  activeModel={activeModel}
                  activePrompt={activePrompt}
                />
              )}

              {activeStage === 7 && (
                <Stage7Retrieval
                  defaultDocuments={config?.default_documents}
                  activePrompt={activePrompt}
                />
              )}

              {activeStage === 8 && (
                <Stage8Summary
                  activeModel={activeModel}
                  activePrompt={activePrompt}
                />
              )}

              {activeStage === 9 && (
                <Stage9Quiz />
              )}
            </>
          )}
        </main>
      </div>

      {/* Model Specs Modal */}
      <ModelInfoModal
        isOpen={isModelInfoOpen}
        onClose={() => setIsModelInfoOpen(false)}
        modelInfo={modelInfo}
        loading={modelInfoLoading}
      />

      {/* Pipeline Tracer Walkthrough Stepper Modal */}
      <PipelineTracerModal
        isOpen={isPipelineTraceOpen}
        onClose={() => setIsPipelineTraceOpen(false)}
        sentence={activePrompt}
        activeModel={activeModel}
      />
    </div>
  )
}
