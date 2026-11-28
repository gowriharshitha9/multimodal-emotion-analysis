import { useState } from 'react'
import './App.css'
import FaceEmotion from './components/FaceEmotion'
import VoiceEmotion from './components/VoiceEmotion'

function App() {
  const [text, setText] = useState('')
  const [textEmotion, setTextEmotion] = useState('—')
  const [textConfidence, setTextConfidence] = useState('—')

  const [faceEmotion, setFaceEmotion] = useState('—')
  const [faceConfidence, setFaceConfidence] = useState(0)

  const [voiceEmotion, setVoiceEmotion] = useState('—')
  const [voiceConfidence, setVoiceConfidence] = useState(0)

  const [analyzingText, setAnalyzingText] = useState(false)

  const analyzeText = async () => {
    if (!text.trim()) {
      alert('Please enter some text.')
      return
    }

    setAnalyzingText(true)

    try {
      const response = await fetch(
        'http://127.0.0.1:8000/api/analyze/text',
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ text }),
        }
      )

      const result = await response.json()

      setTextEmotion(result.emotion ?? 'Unknown')
      setTextConfidence(
        result.confidence !== undefined
          ? `${(result.confidence * 100).toFixed(1)}%`
          : '—'
      )
    } catch (error) {
      console.error('Text analysis failed:', error)
      alert('Text analysis failed. Make sure the backend is running.')
    } finally {
      setAnalyzingText(false)
    }
  }

  const normalizeEmotion = (emotion: string) => {
    const value = emotion.toLowerCase().trim()

    const mapping: Record<string, string> = {
      joy: 'happy',
      happiness: 'happy',
      sadness: 'sad',
      anger: 'angry',
      fearful: 'fear',
      surprised: 'surprise',
      calm: 'neutral',
    }

    return mapping[value] ?? value
  }


  const calculateFinalEmotion = () => {
    const results = [
      {
        name: 'Text',
        emotion: textEmotion,
        confidence:
          textConfidence === '—'
            ? 0
            : parseFloat(textConfidence) / 100,
      },
      {
        name: 'Face',
        emotion: faceEmotion,
        confidence: faceConfidence,
      },
      {
        name: 'Voice',
        emotion: voiceEmotion,
        confidence: voiceConfidence,
      },
    ].filter(
      (item) =>
        item.emotion !== '—' &&
        item.emotion !== 'Unknown' &&
        item.emotion !== 'No face' &&
        item.emotion !== 'Error' &&
        item.confidence > 0
    )

    if (results.length === 0) {
      return {
        emotion: '—',
        fusionScore: 0,
        agreement: '0/0',
        activeCount: 0,
        activeList: [],
      }
    }

    const scores: Record<string, number> = {}

    results.forEach((item) => {
      const emotion = normalizeEmotion(item.emotion)
      scores[emotion] = (scores[emotion] ?? 0) + item.confidence
    })

    const finalEmotion = Object.keys(scores).reduce((best, current) =>
      scores[current] > scores[best] ? current : best
    )

    // Fusion Score: Confidence-weighted combined metric across active modalities
    const totalConfidenceSum = results.reduce((acc, r) => acc + r.confidence, 0)
    const finalScore = totalConfidenceSum > 0 ? scores[finalEmotion] / totalConfidenceSum : 0

    const agreeingCount = results.filter(
      (item) => normalizeEmotion(item.emotion) === finalEmotion
    ).length

    return {
      emotion: finalEmotion,
      fusionScore: finalScore,
      agreement: `${agreeingCount}/${results.length}`,
      activeCount: results.length,
      activeList: results,
    }
  }

  const finalResult = calculateFinalEmotion()

  const emotionEmojis: Record<string, string> = {
    happy: '😊',
    sad: '😔',
    angry: '😠',
    fear: '😨',
    disgust: '🤢',
    surprise: '😮',
    neutral: '😐',
  }

  const finalEmoji = emotionEmojis[finalResult.emotion.toLowerCase()] ?? '🧠'
  const textBadgeClass = `badge-${normalizeEmotion(textEmotion)}`

  return (
    <div className="app">
      <header className="header">
        <div className="header-badge">
          <span className="live-dot"></span>
          AI Analysis System • Online
        </div>
        <h1>Multimodal Emotion Analysis</h1>
        <p>Text, facial and speech emotion analysis</p>
      </header>

      <main className="analysis-grid">
        {/* Card 1: Text Analysis (Top-Left) */}
        <section className="card">
          <div className="card-header">
            <div>
              <div className="card-title">
                <span className="card-icon">📝</span>
                <h2>Text Analysis</h2>
              </div>
              <p className="card-subtitle">Natural language sentiment & emotion parser</p>
            </div>
          </div>

          <div className="card-body">
            <textarea
              className="text-area"
              placeholder="Enter sentence or passage to analyze..."
              value={text}
              onChange={(e) => setText(e.target.value)}
            />

            <button
              className="button"
              onClick={analyzeText}
              disabled={analyzingText}
            >
              {analyzingText ? 'Analyzing text...' : '📝 Analyze Text'}
            </button>
          </div>

          <div className="result-box">
            <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
              <span className={`emotion-badge ${textBadgeClass}`}>
                <span>{emotionEmojis[normalizeEmotion(textEmotion)] ?? '📝'}</span>
                <span>{textEmotion}</span>
              </span>
            </div>
            <div className="confidence-text">
              Confidence: <span className="confidence-value">{textConfidence}</span>
            </div>
          </div>
        </section>

        {/* Card 2: Facial Analysis (Top-Right) */}
        <FaceEmotion
          onResult={(emotion, confidence) => {
            setFaceEmotion(emotion)
            setFaceConfidence(confidence)
          }}
        />

        {/* Card 3: Speech Analysis (Bottom-Left) */}
        <VoiceEmotion
          onResult={(emotion, confidence) => {
            setVoiceEmotion(emotion)
            setVoiceConfidence(confidence)
          }}
        />

        {/* Card 4: Emotional Indicator (Bottom-Right) */}
        <section className="card result-card">
          <div className="card-header">
            <div>
              <div className="card-title">
                <span className="card-icon">🧠</span>
                <h2>Emotional Indicator</h2>
              </div>
              <p className="card-subtitle">Confidence-weighted multimodal decision engine</p>
            </div>
            {finalResult.activeCount > 0 && (
              <span className="agreement-badge">
                🤝 Agreement: {finalResult.agreement}
              </span>
            )}
          </div>

          <div className="card-body">
            <div className="indicator-hero">
              <div className="indicator-emoji">{finalEmoji}</div>
              <div className="indicator-title">
                {finalResult.emotion === '—' ? 'Awaiting Input' : finalResult.emotion}
              </div>
            </div>

            <div className="fusion-score-box">
              <div className="fusion-metric-row">
                <span className="metric-label">Fusion Score</span>
                <span className="metric-val">
                  {finalResult.fusionScore > 0
                    ? `${(finalResult.fusionScore * 100).toFixed(1)}%`
                    : '—'}
                </span>
              </div>
              <div
                style={{
                  width: '100%',
                  height: '6px',
                  background: 'rgba(255, 255, 255, 0.1)',
                  borderRadius: '3px',
                  overflow: 'hidden',
                }}
              >
                <div
                  style={{
                    height: '100%',
                    width: `${(finalResult.fusionScore * 100).toFixed(1)}%`,
                    background: 'linear-gradient(90deg, #38bdf8 0%, #818cf8 100%)',
                    transition: 'width 0.4s ease',
                  }}
                />
              </div>
            </div>
          </div>

          {/* Active Modalities Breakdown */}
          <div className="modalities-summary">
            <div className="modality-chip">
              <div className="modality-name">Text</div>
              <div className="modality-val">{textEmotion}</div>
            </div>
            <div className="modality-chip">
              <div className="modality-name">Face</div>
              <div className="modality-val">{faceEmotion}</div>
            </div>
            <div className="modality-chip">
              <div className="modality-name">Voice</div>
              <div className="modality-val">{voiceEmotion}</div>
            </div>
          </div>
        </section>
      </main>
    </div>
  )
}

export default App