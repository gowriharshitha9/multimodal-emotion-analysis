import { useEffect, useRef, useState } from 'react'

function FaceEmotion({
  onResult,
}: {
  onResult: (emotion: string, confidence: number) => void
}) {
  const videoRef = useRef<HTMLVideoElement>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const intervalRef = useRef<number | null>(null)
  const imageInputRef = useRef<HTMLInputElement>(null)

  // Modes: 'webcam' | 'upload'
  const [activeTab, setActiveTab] = useState<'webcam' | 'upload'>('webcam')

  // Webcam & General Prediction State
  const [cameraOn, setCameraOn] = useState(false)
  const [emotion, setEmotion] = useState('—')
  const [confidence, setConfidence] = useState('—')
  const [analyzing, setAnalyzing] = useState(false)
  const [faceDetected, setFaceDetected] = useState<boolean | null>(null)
  const [message, setMessage] = useState<string | null>(null)

  // Upload Image Mode State
  const [uploadedImageSrc, setUploadedImageSrc] = useState<string | null>(null)

  // ------------------------------------------------------------------
  // 1. WEBCAM ANALYSIS PIPELINE
  // ------------------------------------------------------------------
  const analyzeFrame = async () => {
    const video = videoRef.current
    const canvas = canvasRef.current

    if (!video || !canvas || video.readyState < 2) return

    const context = canvas.getContext('2d')
    if (!context) return

    canvas.width = video.videoWidth
    canvas.height = video.videoHeight

    context.drawImage(video, 0, 0, canvas.width, canvas.height)

    canvas.toBlob(async (blob) => {
      if (!blob) return

      const formData = new FormData()
      formData.append('file', blob, 'face.jpg')

      setAnalyzing(true)

      try {
        const response = await fetch('http://127.0.0.1:8000/api/analyze/face', {
          method: 'POST',
          body: formData,
        })

        const result = await response.json()

        if (result.face_detected) {
          const faceEmotion = result.emotion ?? 'Unknown'
          const faceConfidence = result.confidence ?? 0

          setEmotion(faceEmotion)
          setConfidence(`${(faceConfidence * 100).toFixed(1)}%`)
          setFaceDetected(true)
          setMessage(null)

          onResult(faceEmotion, faceConfidence)
        } else {
          setFaceDetected(false)
          setMessage('No face detected in video frame.')
        }
      } catch (error) {
        console.error('Face API error:', error)
      } finally {
        setAnalyzing(false)
      }
    }, 'image/jpeg', 0.85)
  }

  const startCamera = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 640 },
          height: { ideal: 480 },
          facingMode: 'user',
        },
        audio: false,
      })

      streamRef.current = stream
      const video = videoRef.current

      if (video) {
        video.srcObject = stream
        await video.play()
      }

      setCameraOn(true)
      intervalRef.current = window.setInterval(analyzeFrame, 2500)
    } catch (error) {
      console.error('Camera access failed:', error)
      alert('Unable to access the camera.')
    }
  }

  const stopCamera = () => {
    if (intervalRef.current !== null) {
      window.clearInterval(intervalRef.current)
      intervalRef.current = null
    }

    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop())
      streamRef.current = null
    }

    if (videoRef.current) {
      videoRef.current.srcObject = null
    }

    setCameraOn(false)
    // Preserves the last facial emotion result after stopping camera
  }

  useEffect(() => {
    return () => {
      if (intervalRef.current !== null) {
        window.clearInterval(intervalRef.current)
      }
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((track) => track.stop())
      }
    }
  }, [])

  // ------------------------------------------------------------------
  // 2. IMAGE UPLOAD ANALYSIS PIPELINE
  // Uses SAME facial model & OpenCV face cropping backend (/api/analyze/face)
  // ------------------------------------------------------------------
  const handleImageFileSelect = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (!file) return

    // Preview uploaded image
    const previewUrl = URL.createObjectURL(file)
    setUploadedImageSrc(previewUrl)

    const formData = new FormData()
    formData.append('file', file)

    setAnalyzing(true)
    setMessage(null)

    try {
      const response = await fetch('http://127.0.0.1:8000/api/analyze/face', {
        method: 'POST',
        body: formData,
      })

      const result = await response.json()

      if (result.face_detected) {
        const faceEmotion = result.emotion ?? 'Unknown'
        const faceConfidence = result.confidence ?? 0

        setEmotion(faceEmotion)
        setConfidence(`${(faceConfidence * 100).toFixed(1)}%`)
        setFaceDetected(true)
        setMessage(null)

        onResult(faceEmotion, faceConfidence)
      } else {
        setEmotion('—')
        setConfidence('—')
        setFaceDetected(false)
        setMessage('⚠️ No face detected in uploaded image. Please upload a clear photo with a visible face.')
      }
    } catch (error) {
      console.error('Face image upload analysis error:', error)
      setMessage('Error analyzing uploaded image.')
    } finally {
      setAnalyzing(false)
    }
  }

  // ------------------------------------------------------------------
  // RENDER HELPERS
  // ------------------------------------------------------------------
  const emotionEmoji: Record<string, string> = {
    happy: '😊',
    sad: '😔',
    angry: '😠',
    fear: '😨',
    disgust: '🤢',
    surprise: '😮',
    neutral: '😐',
  }

  const currentEmoji = emotionEmoji[emotion.toLowerCase()] ?? '📷'
  const badgeClass = `badge-${emotion.toLowerCase()}`

  return (
    <section className="card">
      <div className="card-header">
        <div>
          <div className="card-title">
            <span className="card-icon">📷</span>
            <h2>Facial Analysis</h2>
          </div>
          <p className="card-subtitle">Webcam stream & Image Upload</p>
        </div>

        {cameraOn && activeTab === 'webcam' && (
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
            LIVE
          </div>
        )}
      </div>

      {/* Mode Navigation Tabs */}
      <div
        style={{
          display: 'flex',
          gap: '8px',
          margin: '0 0 16px',
          background: 'rgba(15, 23, 42, 0.6)',
          padding: '4px',
          borderRadius: '12px',
          border: '1px solid rgba(255,255,255,0.08)',
        }}
      >
        <button
          onClick={() => {
            setActiveTab('webcam')
          }}
          style={{
            flex: 1,
            padding: '8px 10px',
            borderRadius: '8px',
            border: 'none',
            background: activeTab === 'webcam' ? '#3b82f6' : 'transparent',
            color: activeTab === 'webcam' ? '#fff' : '#94a3b8',
            fontSize: '12px',
            fontWeight: 600,
            cursor: 'pointer',
            transition: 'all 0.2s',
          }}
        >
          📷 Live Webcam
        </button>

        <button
          onClick={() => {
            if (cameraOn) stopCamera()
            setActiveTab('upload')
          }}
          style={{
            flex: 1,
            padding: '8px 10px',
            borderRadius: '8px',
            border: 'none',
            background: activeTab === 'upload' ? '#3b82f6' : 'transparent',
            color: activeTab === 'upload' ? '#fff' : '#94a3b8',
            fontSize: '12px',
            fontWeight: 600,
            cursor: 'pointer',
            transition: 'all 0.2s',
          }}
        >
          🖼️ Upload Image
        </button>
      </div>

      <div className="card-body">
        {/* TAB 1: WEBCAM MODE */}
        {activeTab === 'webcam' && (
          <>
            <div
              style={{
                position: 'relative',
                width: '100%',
                height: '170px',
                borderRadius: '14px',
                overflow: 'hidden',
                background: 'rgba(15, 23, 42, 0.8)',
                border: '1px solid rgba(255, 255, 255, 0.1)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
              }}
            >
              {/* Video Element is ALWAYS mounted in DOM */}
              <video
                ref={videoRef}
                autoPlay
                playsInline
                muted
                style={{
                  width: '100%',
                  height: '100%',
                  objectFit: 'contain',
                  display: cameraOn ? 'block' : 'none',
                  background: '#0f172a',
                }}
              />

              {!cameraOn && (
                <div style={{ textAlign: 'center', color: '#94a3b8' }}>
                  <div style={{ fontSize: '32px', marginBottom: '6px' }}>📷</div>
                  <div style={{ fontSize: '13px', fontWeight: 600 }}>Camera Offline</div>
                  <div style={{ fontSize: '11px', opacity: 0.7, marginTop: '2px' }}>
                    Start camera to track facial expressions
                  </div>
                </div>
              )}

              {cameraOn && analyzing && (
                <div
                  style={{
                    position: 'absolute',
                    bottom: '10px',
                    left: '50%',
                    transform: 'translateX(-50%)',
                    padding: '4px 12px',
                    borderRadius: '14px',
                    background: 'rgba(15, 23, 42, 0.85)',
                    color: '#f8fafc',
                    fontSize: '11px',
                    border: '1px solid rgba(255, 255, 255, 0.1)',
                  }}
                >
                  Scanning expression...
                </div>
              )}
            </div>

            <canvas ref={canvasRef} style={{ display: 'none' }} />

            <button
              className={`button ${cameraOn ? 'button-secondary' : ''}`}
              onClick={cameraOn ? stopCamera : startCamera}
            >
              {cameraOn ? '⏹ Stop Camera' : '📷 Start Camera'}
            </button>
          </>
        )}

        {/* TAB 2: UPLOAD IMAGE MODE */}
        {activeTab === 'upload' && (
          <>
            <div
              style={{
                position: 'relative',
                width: '100%',
                height: '170px',
                borderRadius: '14px',
                overflow: 'hidden',
                background: 'rgba(15, 23, 42, 0.8)',
                border: '1px dashed rgba(255, 255, 255, 0.2)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
              }}
            >
              {uploadedImageSrc ? (
                <img
                  src={uploadedImageSrc}
                  alt="Uploaded Face"
                  style={{
                    width: '100%',
                    height: '100%',
                    objectFit: 'contain',
                    background: '#0f172a',
                  }}
                />
              ) : (
                <div style={{ textAlign: 'center', color: '#94a3b8' }}>
                  <div style={{ fontSize: '32px', marginBottom: '6px' }}>🖼️</div>
                  <div style={{ fontSize: '13px', fontWeight: 600 }}>Select Photo</div>
                  <div style={{ fontSize: '11px', opacity: 0.7, marginTop: '2px' }}>
                    Supports JPG, JPEG, PNG
                  </div>
                </div>
              )}

              {analyzing && (
                <div
                  style={{
                    position: 'absolute',
                    bottom: '10px',
                    left: '50%',
                    transform: 'translateX(-50%)',
                    padding: '4px 12px',
                    borderRadius: '14px',
                    background: 'rgba(15, 23, 42, 0.85)',
                    color: '#f8fafc',
                    fontSize: '11px',
                    border: '1px solid rgba(255, 255, 255, 0.1)',
                  }}
                >
                  Cropping face & predicting emotion...
                </div>
              )}
            </div>

            <input
              type="file"
              ref={imageInputRef}
              accept="image/jpeg,image/png,image/jpg"
              style={{ display: 'none' }}
              onChange={handleImageFileSelect}
            />

            <button className="button" onClick={() => imageInputRef.current?.click()}>
              🖼️ Upload & Analyze Image
            </button>
          </>
        )}
      </div>

      {/* Warning message if no face detected in uploaded image or frame */}
      {message && (
        <div
          style={{
            marginTop: '10px',
            padding: '8px 12px',
            borderRadius: '10px',
            background: 'rgba(239, 68, 68, 0.15)',
            border: '1px solid rgba(239, 68, 68, 0.3)',
            color: '#f87171',
            fontSize: '12px',
          }}
        >
          {message}
        </div>
      )}

      {/* Result Display - preserved across modes */}
      <div className="result-box">
        <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
          <span className={`emotion-badge ${badgeClass}`}>
            <span>{currentEmoji}</span>
            <span>{emotion}</span>
          </span>
        </div>

        <div style={{ textAlign: 'right' }}>
          <div className="confidence-text">
            Face Detected: <span className="confidence-value">{faceDetected === null ? '—' : faceDetected ? 'Yes' : 'No'}</span>
          </div>
          <div className="confidence-text">
            Confidence: <span className="confidence-value">{confidence}</span>
          </div>
        </div>
      </div>
    </section>
  )
}

export default FaceEmotion