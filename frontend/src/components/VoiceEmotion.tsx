import { useRef, useState } from 'react'

function VoiceEmotion({
  onResult,
}: {
  onResult: (emotion: string, confidence: number) => void
}) {
  const mediaRecorderRef = useRef<MediaRecorder | null>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const audioChunksRef = useRef<Blob[]>([])

  const [recording, setRecording] = useState(false)
  const [audioUrl, setAudioUrl] = useState<string | null>(null)
  const [emotion, setEmotion] = useState('—')
  const [confidence, setConfidence] = useState('—')
  const [analyzing, setAnalyzing] = useState(false)

  const startRecording = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: true,
      })

      streamRef.current = stream
      audioChunksRef.current = []

      const mimeTypes = [
        'audio/webm;codecs=opus',
        'audio/webm',
      ]

      const supportedType =
        mimeTypes.find((type) => MediaRecorder.isTypeSupported(type)) || ''

      const recorder = supportedType
        ? new MediaRecorder(stream, { mimeType: supportedType })
        : new MediaRecorder(stream)

      mediaRecorderRef.current = recorder

      recorder.ondataavailable = (event) => {
        if (event.data && event.data.size > 0) {
          audioChunksRef.current.push(event.data)
        }
      }

      recorder.onstop = async () => {
        const audioBlob = new Blob(audioChunksRef.current, {
          type: recorder.mimeType || 'audio/webm',
        })

        const url = URL.createObjectURL(audioBlob)
        setAudioUrl(url)

        // Stop mic, keep last result visible
        stream.getTracks().forEach((track) => track.stop())
        streamRef.current = null
        setRecording(false)

        if (audioBlob.size === 0) {
          console.error('EMPTY AUDIO RECORDING')
          return
        }

        const formData = new FormData()
        formData.append('file', audioBlob, 'voice.webm')

        setAnalyzing(true)

        try {
          const response = await fetch(
            'http://127.0.0.1:8000/api/analyze/voice',
            {
              method: 'POST',
              body: formData,
            }
          )

          if (!response.ok) {
            throw new Error(`Voice API returned ${response.status}`)
          }

          const result = await response.json()

          const voiceEmotion = result.emotion ?? 'Unknown'
          const voiceConfidence = result.confidence ?? 0

          setEmotion(voiceEmotion)

          setConfidence(
            result.confidence !== undefined
              ? `${(voiceConfidence * 100).toFixed(1)}%`
              : '—'
          )

          onResult(voiceEmotion, voiceConfidence)
        } catch (error) {
          console.error('Voice API error:', error)
          setEmotion('Error')
          setConfidence('—')
        } finally {
          setAnalyzing(false)
        }
      }

      recorder.start()
      setRecording(true)
    } catch (error) {
      console.error('Microphone error:', error)
      alert('Unable to access microphone.')
    }
  }

  const stopRecording = () => {
    const recorder = mediaRecorderRef.current

    if (recorder && recorder.state === 'recording') {
      recorder.stop()
    }
  }

  const emotionEmoji: Record<string, string> = {
    happy: '😊',
    sad: '😔',
    angry: '😠',
    fear: '😨',
    disgust: '🤢',
    surprise: '😮',
    neutral: '😐',
  }

  const currentEmoji = emotionEmoji[emotion.toLowerCase()] ?? '🎙️'
  const badgeClass = `badge-${emotion.toLowerCase()}`

  return (
    <section className="card">
      <div className="card-header">
        <div>
          <div className="card-title">
            <span className="card-icon">🎙️</span>
            <h2>Speech Analysis</h2>
          </div>
          <p className="card-subtitle">Acoustic tone & speech emotion detection</p>
        </div>

        {recording && (
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: '6px',
              padding: '4px 10px',
              borderRadius: '20px',
              background: 'rgba(239, 68, 68, 0.15)',
              color: '#f87171',
              fontSize: '12px',
              fontWeight: 700,
              border: '1px solid rgba(239, 68, 68, 0.3)',
            }}
          >
            <span
              style={{
                width: '6px',
                height: '6px',
                borderRadius: '50%',
                background: '#ef4444',
                boxShadow: '0 0 8px #ef4444',
              }}
            />
            REC
          </div>
        )}
      </div>

      <div className="card-body">
        <div
          style={{
            height: '170px',
            borderRadius: '14px',
            background: 'rgba(15, 23, 42, 0.8)',
            border: '1px solid rgba(255, 255, 255, 0.1)',
            padding: '16px',
            display: 'flex',
            flexDirection: 'column',
            alignItems: 'center',
            justifyContent: 'center',
            textAlign: 'center',
          }}
        >
          <div style={{ fontSize: '32px', marginBottom: '8px' }}>
            {recording ? '🔴' : '🎙️'}
          </div>

          <div style={{ fontSize: '13px', fontWeight: 600, color: '#f8fafc' }}>
            {recording ? 'Recording audio...' : analyzing ? 'Analyzing speech...' : 'Microphone Ready'}
          </div>

          {audioUrl && !recording && (
            <div style={{ width: '100%', marginTop: '10px' }}>
              <audio
                controls
                preload="auto"
                src={audioUrl}
                style={{
                  width: '100%',
                  height: '32px',
                  borderRadius: '8px',
                }}
              />
            </div>
          )}
        </div>

        {!recording ? (
          <button className="button" onClick={startRecording}>
            🎙️ Start Recording
          </button>
        ) : (
          <button className="button button-secondary" onClick={stopRecording}>
            ⏹ Stop Recording
          </button>
        )}
      </div>

      {/* Result Display - preserved after stopping recording */}
      <div className="result-box">
        <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
          <span className={`emotion-badge ${badgeClass}`}>
            <span>{currentEmoji}</span>
            <span>{emotion}</span>
          </span>
        </div>
        <div className="confidence-text">
          Confidence: <span className="confidence-value">{confidence}</span>
        </div>
      </div>
    </section>
  )
}

export default VoiceEmotion
