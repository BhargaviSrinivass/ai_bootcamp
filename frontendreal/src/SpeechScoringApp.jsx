import React, { useState, useRef, useEffect } from 'react';
import { Mic, Square, RefreshCw, CheckCircle, XCircle, AlertCircle, Shuffle, Volume2 } from 'lucide-react';
import sentencesData from './sentences.json';
import './SpeechScoringApp.css';

const SpeechScoringApp = () => {
  const [selectedCategory, setSelectedCategory] = useState('beginner');
  const [selectedSentence, setSelectedSentence] = useState('');
  const [currentSentenceIndex, setCurrentSentenceIndex] = useState(0);
  const [isRecording, setIsRecording] = useState(false);
  const [recordingTime, setRecordingTime] = useState(0);
  const [isLoading, setIsLoading] = useState(false);
  const [loadingMessage, setLoadingMessage] = useState('');
  const [results, setResults] = useState(null);
  const [error, setError] = useState(null);
  const [backendStatus, setBackendStatus] = useState('unchecked');
  const [useMockData, setUseMockData] = useState(false);
  const [speakingWord, setSpeakingWord] = useState(null);
  
  const mediaRecorderRef = useRef(null);
  const audioChunksRef = useRef([]);
  const timerRef = useRef(null);
  const fileInputRef = useRef(null);
  const synthRef = useRef(window.speechSynthesis);

  const BACKEND_URL = 'http://127.0.0.1:5000';

  useEffect(() => {
    loadSentence(0);
  }, [selectedCategory]);

  useEffect(() => {
    checkBackendStatus();
    return () => {
      if (timerRef.current) clearInterval(timerRef.current);
      if (synthRef.current.speaking) {
        synthRef.current.cancel();
      }
    };
  }, []);

  const loadSentence = (index) => {
    const category = sentencesData.categories[selectedCategory];
    if (category && category.sentences[index]) {
      setSelectedSentence(category.sentences[index]);
      setCurrentSentenceIndex(index);
    }
  };

  const getRandomSentence = () => {
    const category = sentencesData.categories[selectedCategory];
    const randomIndex = Math.floor(Math.random() * category.sentences.length);
    loadSentence(randomIndex);
    setResults(null);
    setError(null);
  };

  const nextSentence = () => {
    const category = sentencesData.categories[selectedCategory];
    const nextIndex = (currentSentenceIndex + 1) % category.sentences.length;
    loadSentence(nextIndex);
    setResults(null);
    setError(null);
  };

  const checkBackendStatus = async () => {
    try {
      const controller = new AbortController();
      const timeoutId = setTimeout(() => controller.abort(), 3000);
      
      const response = await fetch(`${BACKEND_URL}/health`, {
        method: 'GET',
        signal: controller.signal
      });
      
      clearTimeout(timeoutId);
      
      if (response.ok) {
        setBackendStatus('connected');
        setUseMockData(false);
      } else {
        setBackendStatus('error');
        setUseMockData(true);
      }
    } catch (err) {
      setBackendStatus('disconnected');
      setUseMockData(true);
    }
  };

  const generateMockResults = () => {
    const words = selectedSentence.split(' ');
    const totalWords = words.length;
    const correctCount = Math.floor(totalWords * (0.7 + Math.random() * 0.2));
    
    const shuffled = [...words].sort(() => Math.random() - 0.5);
    const correctWords = shuffled.slice(0, correctCount);
    const wrongWords = shuffled.slice(correctCount);

    return {
      word_lists: {
        correct_words: correctWords,
        wrong_words: wrongWords
      },
      accuracy_percent: Math.round((correctCount / totalWords) * 100),
      total_words: totalWords,
      correct_count: correctCount,
      wrong_count: wrongWords.length,
      predicted_text: selectedSentence,
      expected_text: selectedSentence
    };
  };

  const speakWord = (word) => {
    if (synthRef.current.speaking) {
      synthRef.current.cancel();
    }

    setSpeakingWord(word);
    
    const utterance = new SpeechSynthesisUtterance(word);
    utterance.rate = 0.8;
    utterance.pitch = 1;
    utterance.volume = 1;
    
    utterance.onend = () => {
      setTimeout(() => setSpeakingWord(null), 300);
    };
    
    utterance.onerror = () => {
      setSpeakingWord(null);
    };
    
    synthRef.current.speak(utterance);
  };

  const startRecording = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ 
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          sampleRate: 44100,
        } 
      });
      mediaRecorderRef.current = new MediaRecorder(stream, {
        mimeType: 'audio/webm;codecs=opus'
      });
      audioChunksRef.current = [];

      mediaRecorderRef.current.ondataavailable = (event) => {
        audioChunksRef.current.push(event.data);
      };

      mediaRecorderRef.current.onstop = async () => {
        const audioBlob = new Blob(audioChunksRef.current, { type: 'audio/webm' });
        await uploadAudio(audioBlob);
        stream.getTracks().forEach(track => track.stop());
      };

      mediaRecorderRef.current.start();
      setIsRecording(true);
      setRecordingTime(0);
      setError(null);
      
      timerRef.current = setInterval(() => {
        setRecordingTime(prev => prev + 1);
      }, 1000);
    } catch (err) {
      setError('Cannot access microphone. Please check permissions.');
      console.error('Microphone error:', err);
    }
  };

  const stopRecording = () => {
    if (mediaRecorderRef.current && isRecording) {
      mediaRecorderRef.current.stop();
      setIsRecording(false);
      if (timerRef.current) {
        clearInterval(timerRef.current);
      }
    }
  };

  const handleFileUpload = async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    await uploadAudio(file);
  };

  const uploadAudio = async (audioFile) => {
    setIsLoading(true);
    setLoadingMessage('Analyzing your speech...');
    setError(null);
    setResults(null);

    if (useMockData) {
      await new Promise(resolve => setTimeout(resolve, 2000));
      const mockResults = generateMockResults();
      setResults(mockResults);
      setIsLoading(false);
      return;
    }

    const formData = new FormData();
    formData.append('audio_file', audioFile);
    formData.append('expected_text', selectedSentence);

    try {
      const response = await fetch(`${BACKEND_URL}/analyze`, {
        method: 'POST',
        body: formData
      });

      if (!response.ok) {
        throw new Error(`Server error: ${response.status}`);
      }

      const data = await response.json();
      setResults(data);
    } catch (err) {
      console.error('Upload error:', err);
      setError(`Backend connection failed. ${err.message}`);
      setBackendStatus('disconnected');
      setUseMockData(true);
    } finally {
      setIsLoading(false);
      setLoadingMessage('');
    }
  };

  const formatTime = (seconds) => {
    const mins = Math.floor(seconds / 60);
    const secs = seconds % 60;
    return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
  };

  const getScoreColor = (score) => {
    if (score >= 80) return 'score-high';
    if (score >= 60) return 'score-medium';
    return 'score-low';
  };

  const getScoreBgColor = (score) => {
    if (score >= 80) return 'score-bg-high';
    if (score >= 60) return 'score-bg-medium';
    return 'score-bg-low';
  };

  const resetUI = () => {
    setResults(null);
    setError(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  const getStatusBadge = () => {
    switch (backendStatus) {
      case 'connected':
        return (
          <div className="status-badge status-connected">
            <div className="status-dot"></div>
            Backend Connected
          </div>
        );
      case 'disconnected':
        return (
          <div className="status-badge status-disconnected">
            <AlertCircle size={14} />
            Demo Mode (No Backend)
          </div>
        );
      default:
        return (
          <div className="status-badge status-checking">
            Checking...
          </div>
        );
    }
  };

  const getCategoryInfo = () => {
    return sentencesData.categories[selectedCategory];
  };

  const getSentenceCount = () => {
    return sentencesData.categories[selectedCategory]?.sentences.length || 0;
  };

  return (
    <div className="speech-app">
      <div className="app-container">
        {/* Header */}
        <div className="app-header">
          <div className="header-content">
            <div className="logo-icon">
              <Mic size={32} />
            </div>
            <h1 className="app-title">Speech Pronunciation Scorer</h1>
          </div>
          <p className="app-subtitle">Practice your pronunciation and get instant feedback</p>
          <div className="status-container">
            {getStatusBadge()}
          </div>
        </div>

        {/* Backend Warning */}
        {backendStatus === 'disconnected' && (
          <div className="warning-banner">
            <div className="warning-content">
              <AlertCircle size={24} />
              <div className="warning-text">
                <h4 className="warning-title">Backend Not Connected</h4>
                <p className="warning-description">
                  The Flask backend is not running. Currently showing demo results.
                </p>
                <button
                  onClick={checkBackendStatus}
                  className="retry-button"
                >
                  Retry Connection
                </button>
              </div>
            </div>
          </div>
        )}

        {/* Category Selection */}
        <div className="controls-grid">
          <div className="control-group">
            <label className="control-label">Select Category:</label>
            <select 
              value={selectedCategory}
              onChange={(e) => {
                setSelectedCategory(e.target.value);
                setResults(null);
                setError(null);
              }}
              className="category-select"
            >
              {Object.keys(sentencesData.categories).map(key => (
                <option key={key} value={key}>
                  {sentencesData.categories[key].name}
                </option>
              ))}
            </select>
            <p className="control-description">
              {getCategoryInfo().description}
            </p>
          </div>

          <div className="control-group">
            <label className="control-label">Sentence Navigation:</label>
            <div className="navigation-buttons">
              <button
                onClick={nextSentence}
                className="nav-button next-button"
              >
                Next Sentence
              </button>
              <button
                onClick={getRandomSentence}
                className="nav-button random-button"
              >
                <Shuffle size={16} />
                Random
              </button>
            </div>
            <p className="control-description">
              Sentence {currentSentenceIndex + 1} of {getSentenceCount()}
            </p>
          </div>
        </div>

        {/* Sentence Display */}
        <div className="sentence-card">
          <h2 className="sentence-title">
            📖 Practice Sentence
          </h2>
          <p className="sentence-text">
            {selectedSentence}
          </p>
        </div>

        {/* Recording Section */}
        <div className="recording-section">
          <div className="recording-controls">
            {!isRecording ? (
              <button
                onClick={startRecording}
                className="record-button start-recording"
              >
                <Mic size={20} />
                Start Recording
              </button>
            ) : (
              <button
                onClick={stopRecording}
                className="record-button stop-recording"
              >
                <Square size={20} />
                Stop Recording
              </button>
            )}
          </div>

          {isRecording && (
            <div className="recording-timer">
              <div className="timer-display">
                {formatTime(recordingTime)}
              </div>
              <div className="timer-label">Recording in progress...</div>
            </div>
          )}
        </div>

        {/* Divider */}
        <div className="divider-section">
          <div className="divider-line"></div>
          <span className="divider-text">or</span>
        </div>

        {/* File Upload */}
        <div className="upload-section">
          <label className="upload-label">Upload Audio File:</label>
          <input
            ref={fileInputRef}
            type="file"
            accept="audio/*"
            onChange={handleFileUpload}
            className="file-input"
          />
        </div>

        {/* Loading State */}
        {isLoading && (
          <div className="loading-state">
            <div className="loading-spinner"></div>
            <p className="loading-message">{loadingMessage}</p>
            {useMockData && (
              <p className="loading-demo">(Generating demo results...)</p>
            )}
          </div>
        )}

        {/* Error State */}
        {error && (
          <div className="error-state">
            <XCircle className="error-icon" size={48} />
            <h3 className="error-title">Error</h3>
            <p className="error-description">{error}</p>
            <button
              onClick={resetUI}
              className="error-retry-button"
            >
              Try Again
            </button>
          </div>
        )}

        {/* Results */}
        {results && (
          <div className="results-section">
            <div className="results-header">
              <h3 className="results-title">🎯 Your Results</h3>
              {useMockData && (
                <span className="demo-badge">Demo</span>
              )}
            </div>

            {/* Score Display */}
            <div className={`score-display ${getScoreBgColor(results.accuracy_percent)}`}>
              <div className={`score-value ${getScoreColor(results.accuracy_percent)}`}>
                {results.accuracy_percent}%
              </div>
              <div className="score-stats">
                {results.correct_count} of {results.total_words} words correct
              </div>
            </div>

            {/* Word Lists */}
            <div className="word-lists-grid">
              {/* Correct Words */}
              <div className="word-list correct-words">
                <h4 className="word-list-title">
                  <CheckCircle size={20} />
                  Correct ({results.word_lists.correct_words.length})
                </h4>
                <div className="words-container">
                  {results.word_lists.correct_words.map((word, idx) => (
                    <span 
                      key={idx} 
                      className={`word-bubble correct-word ${speakingWord === word ? 'speaking' : ''}`}
                      onClick={() => speakWord(word)}
                      title="Click to hear pronunciation"
                    >
                      {word}
                      <Volume2 size={12} className="volume-icon" />
                    </span>
                  ))}
                </div>
              </div>

              {/* Wrong Words */}
              <div className="word-list wrong-words">
                <h4 className="word-list-title">
                  <XCircle size={20} />
                  Needs Work ({results.word_lists.wrong_words.length})
                </h4>
                <div className="words-container">
                  {results.word_lists.wrong_words.map((word, idx) => (
                    <span 
                      key={idx} 
                      className={`word-bubble wrong-word ${speakingWord === word ? 'speaking' : ''}`}
                      onClick={() => speakWord(word)}
                      title="Click to hear correct pronunciation"
                    >
                      {word}
                      <Volume2 size={12} className="volume-icon" />
                    </span>
                  ))}
                </div>
              </div>
            </div>

            {/* Action Buttons */}
            <div className="action-buttons">
              <button
                onClick={nextSentence}
                className="action-button next-action"
              >
                Next Sentence
              </button>
              <button
                onClick={resetUI}
                className="action-button retry-action"
              >
                <RefreshCw size={20} />
                Try Again
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};

export default SpeechScoringApp;