import React, { useState, useEffect, useCallback } from 'react';
import debounce from 'lodash/debounce';

// API client with error handling
const api = async (path, opts = {}) => {
  try {
    const res = await fetch(`/api${path}`, {
      headers: { 'Content-Type': 'application/json' },
      ...opts,
      body: opts.body ? JSON.stringify(opts.body) : undefined,
    });
    if (!res.ok) {
      const error = await res.text();
      throw new Error(error || `HTTP ${res.status}`);
    }
    return await res.json();
  } catch (error) {
    console.error('API Error:', error);
    throw error;
  }
};

// Field validation rules
const VALIDATORS = {
  first_name: (value) => {
    if (!value) return 'First name is required';
    if (value.length < 2) return 'Must be at least 2 characters';
    return null;
  },
  last_name: (value) => {
    if (!value) return 'Last name is required';
    if (value.length < 2) return 'Must be at least 2 characters';
    return null;
  },
  ssn: (value) => {
    if (!value) return 'SSN is required';
    if (!/^\d{3}-\d{2}-\d{4}$/.test(value)) return 'Must be in format XXX-XX-XXXX';
    return null;
  },
  email: (value) => {
    if (!value) return 'Email is required';
    if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(value)) return 'Invalid email format';
    return null;
  },
  phone: (value) => {
    if (!value) return 'Phone number is required';
    if (!/^\d{3}-\d{3}-\d{4}$/.test(value)) return 'Must be in format XXX-XXX-XXXX';
    return null;
  },
  application_amount: (value) => {
    const amount = parseFloat(value);
    if (isNaN(amount)) return 'Must be a valid number';
    if (amount <= 0) return 'Must be greater than 0';
    return null;
  },
  income: (value) => {
    const income = parseFloat(value);
    if (isNaN(income)) return 'Must be a valid number';
    if (income < 0) return 'Cannot be negative';
    return null;
  },
  dob: (value) => {
    if (!value) return 'Date of birth is required';
    const dob = new Date(value);
    const today = new Date();
    const minAge = 18;
    const maxAge = 120;
    const age = today.getFullYear() - dob.getFullYear();
    
    if (isNaN(dob.getTime())) return 'Invalid date';
    if (age < minAge) return `Must be at least ${minAge} years old`;
    if (age > maxAge) return `Age cannot exceed ${maxAge} years`;
    return null;
  },
};

// Format currency
const formatCurrency = (amount) => {
  return new Intl.NumberFormat('en-US', {
    style: 'currency',
    currency: 'USD',
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  }).format(amount);
};

// Risk level colors
const RISK_COLORS = {
  low: 'bg-green-100 text-green-800',
  medium: 'bg-yellow-100 text-yellow-800',
  high: 'bg-red-100 text-red-800',
};

const App = () => {
  // Form state
  const [form, setForm] = useState({
    first_name: '',
    last_name: '',
    ssn: '',
    email: '',
    phone: '',
    address: '',
    dob: '',
    application_amount: '',
    income: '',
    ip_address: '',
  });

  // UI state
  const [errors, setErrors] = useState({});
  const [touched, setTouched] = useState({});
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [analysisResult, setAnalysisResult] = useState(null);
  const [testScenarios, setTestScenarios] = useState([]);
  const [isLoading, setIsLoading] = useState(true);
  const [activeTab, setActiveTab] = useState('form');
  const [fieldValidations, setFieldValidations] = useState({});

  // Load test scenarios on mount
  useEffect(() => {
    const loadTestScenarios = async () => {
      try {
        const data = await api('/get-test-identities');
        setTestScenarios(data.data);
      } catch (error) {
        console.error('Failed to load test scenarios:', error);
      } finally {
        setIsLoading(false);
      }
    };

    loadTestScenarios();
  }, []);

  // Validate a single field
  const validateField = useCallback((name, value) => {
    const validator = VALIDATORS[name];
    return validator ? validator(value) : null;
  }, []);

  // Debounced field validation
  const debouncedValidate = useCallback(
    debounce(async (name, value) => {
      const error = validateField(name, value);
      setErrors((prev) => ({ ...prev, [name]: error }));
      
      // Additional server-side validation for certain fields
      if (['ssn', 'email', 'phone'].includes(name) && !error) {
        try {
          const result = await api('/validate-field', {
            method: 'POST',
            body: { field_name: name, field_value: value },
          });
          
          if (result.valid === false) {
            setErrors((prev) => ({ ...prev, [name]: result.message || 'Invalid value' }));
          }
        } catch (error) {
          console.error(`Error validating ${name}:`, error);
        }
      }
    }, 500),
    [validateField]
  );

  // Handle form field changes
  const handleChange = (e) => {
    const { name, value, type, checked } = e.target;
    const fieldValue = type === 'checkbox' ? checked : value;

    setForm((prev) => ({ ...prev, [name]: fieldValue }));
    
    // Only validate and show errors for touched fields
    if (touched[name]) {
      debouncedValidate(name, fieldValue);
    }
  };

  // Handle field blur (mark as touched and validate)
  const handleBlur = (e) => {
    const { name, value } = e.target;
    setTouched((prev) => ({ ...prev, [name]: true }));
    
    // Validate immediately on blur
    const error = validateField(name, value);
    setErrors((prev) => ({ ...prev, [name]: error }));
  };

  // Load a test scenario
  const loadScenario = (scenario) => {
    setForm({
      first_name: scenario.first_name || '',
      last_name: scenario.last_name || '',
      ssn: scenario.ssn || '',
      email: scenario.email || '',
      phone: scenario.phone || '',
      address: scenario.address || '',
      dob: scenario.dob || '',
      application_amount: scenario.application_amount || '',
      income: scenario.income || '',
      ip_address: scenario.ip_address || '',
    });
    
    // Mark all fields as touched to show validation
    setTouched({
      first_name: true,
      last_name: true,
      ssn: true,
      email: true,
      phone: true,
      address: true,
      dob: true,
      application_amount: true,
      income: true,
      ip_address: true,
    });
    
    // Clear any previous results
    setAnalysisResult(null);
  };

  // Handle form submission
  const handleSubmit = async (e) => {
    e.preventDefault();
    setIsSubmitting(true);
    
    try {
      // Validate all fields
      const newErrors = {};
      Object.keys(form).forEach((key) => {
        const error = validateField(key, form[key]);
        if (error) newErrors[key] = error;
      });
      
      setErrors(newErrors);
      
      if (Object.keys(newErrors).length > 0) {
        // Mark all fields as touched to show errors
        const allTouched = {};
        Object.keys(form).forEach((key) => {
          allTouched[key] = true;
        });
        setTouched(allTouched);
        return;
      }
      
      // Submit the form
      const result = await api('/analyze-application', {
        method: 'POST',
        body: {
          ...form,
          application_amount: parseFloat(form.application_amount),
          income: parseFloat(form.income),
        },
      });
      
      setAnalysisResult(result);
      setActiveTab('results');
    } catch (error) {
      console.error('Error submitting form:', error);
      setAnalysisResult({
        error: error.message || 'An error occurred while analyzing the application',
      });
    } finally {
      setIsSubmitting(false);
    }
  };

  // Check if the form is valid
  const isFormValid = () => {
    return Object.keys(form).every(
      (key) => !validateField(key, form[key])
    );
  };

  // Render form field with validation
  const renderField = (name, label, type = 'text', options = {}) => {
    const hasError = touched[name] && errors[name];
    const isValid = touched[name] && !errors[name] && form[name];
    
    return (
      <div className="form-group">
        <label className="form-label">
          {label}
          {options.required && <span className="text-red-500 ml-1">*</span>}
        </label>
        <div style={{ position: 'relative' }}>
          <input
            type={type}
            name={name}
            value={form[name]}
            onChange={handleChange}
            onBlur={handleBlur}
            className={`form-input ${hasError ? 'error' : isValid ? 'success' : ''}`}
            disabled={isSubmitting}
            {...options}
          />
          {/* Success/Error Icons */}
          {isValid && (
            <div style={{ 
              position: 'absolute', 
              top: '50%', 
              right: '0.75rem', 
              transform: 'translateY(-50%)',
              pointerEvents: 'none'
            }}>
              <svg className="w-5 h-5" style={{ color: '#059669' }} fill="currentColor" viewBox="0 0 20 20">
                <path fillRule="evenodd" d="M10 18a8 8 0 100-16 8 8 0 000 16zm3.707-9.293a1 1 0 00-1.414-1.414L9 10.586 7.707 9.293a1 1 0 00-1.414 1.414l2 2a1 1 0 001.414 0l4-4z" clipRule="evenodd" />
              </svg>
            </div>
          )}
          {hasError && (
            <div style={{ 
              position: 'absolute', 
              top: '50%', 
              right: '0.75rem', 
              transform: 'translateY(-50%)',
              pointerEvents: 'none'
            }}>
              <svg className="w-5 h-5" style={{ color: '#dc2626' }} fill="currentColor" viewBox="0 0 20 20">
                <path fillRule="evenodd" d="M18 10a8 8 0 11-16 0 8 8 0 0116 0zm-7 4a1 1 0 11-2 0 1 1 0 012 0zm-1-9a1 1 0 00-1 1v4a1 1 0 102 0V6a1 1 0 00-1-1z" clipRule="evenodd" />
              </svg>
            </div>
          )}
        </div>
        {hasError && (
          <div className="form-error">
            <svg className="w-4 h-4 mr-1 flex-shrink-0" style={{ color: '#dc2626', marginTop: '2px' }} fill="currentColor" viewBox="0 0 20 20">
              <path fillRule="evenodd" d="M18 10a8 8 0 11-16 0 8 8 0 0116 0zm-7 4a1 1 0 11-2 0 1 1 0 012 0zm-1-9a1 1 0 00-1 1v4a1 1 0 102 0V6a1 1 0 00-1-1z" clipRule="evenodd" />
            </svg>
            {errors[name]}
          </div>
        )}
      </div>
    );
  };

  // Helper function to get random item from array
  const getRandomItem = (array) => {
    if (!array || array.length === 0) return null;
    return array[Math.floor(Math.random() * array.length)];
  };

  // Load random legitimate example
  const loadRandomLegitimate = () => {
    const legitimateExamples = [
      ...(testScenarios.legitimate || []),
      ...(testScenarios.medium_risk || [])
    ];
    const randomExample = getRandomItem(legitimateExamples);
    if (randomExample) {
      loadScenario(randomExample);
    }
  };

  // Load random synthetic example
  const loadRandomSynthetic = () => {
    const syntheticExamples = testScenarios.synthetic_fraud || [];
    const randomExample = getRandomItem(syntheticExamples);
    if (randomExample) {
      loadScenario(randomExample);
    }
  };

  // Render test scenario buttons
  const renderTestScenarios = () => {
    if (isLoading) return <div className="text-gray-500">Loading test scenarios...</div>;
    
    return (
      <div className="flex flex-col space-y-3" style={{ gap: '0.75rem' }}>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          <button
            type="button"
            onClick={loadRandomLegitimate}
            className="btn btn-success w-full"
            disabled={!testScenarios.legitimate?.length && !testScenarios.medium_risk?.length}
          >
            <div className="flex flex-col items-center">
              <span className="text-lg">✅</span>
              <span className="font-medium">Load Legitimate</span>
              <span className="text-xs opacity-75">Low Risk Example</span>
            </div>
          </button>
          
          <button
            type="button"
            onClick={loadRandomSynthetic}
            className="btn btn-danger w-full"
            disabled={!testScenarios.synthetic_fraud?.length}
          >
            <div className="flex flex-col items-center">
              <span className="text-lg">🚨</span>
              <span className="font-medium">Load Synthetic</span>
              <span className="text-xs opacity-75">High Risk Example</span>
            </div>
          </button>
        </div>

        <button
          type="button"
          onClick={() => {
            setForm({
              first_name: '',
              last_name: '',
              ssn: '',
              email: '',
              phone: '',
              address: '',
              dob: '',
              application_amount: '',
              income: '',
              ip_address: '',
            });
            setTouched({});
            setErrors({});
            setAnalysisResult(null);
          }}
          className="btn btn-light w-full"
        >
          <span className="text-lg">🗑️</span>
          <span className="ml-2">Clear Form</span>
        </button>
      </div>
    );
  };

  // Render analysis results
  const renderResults = () => {
    if (!analysisResult) return null;
    
    if (analysisResult.error) {
      return (
        <div className="p-4 mb-6 text-red-700 bg-red-50 border border-red-200 rounded-lg">
          <div className="flex items-start">
            <svg className="h-5 w-5 text-red-500 mt-0.5 mr-3 flex-shrink-0" fill="currentColor" viewBox="0 0 20 20">
              <path fillRule="evenodd" d="M18 10a8 8 0 11-16 0 8 8 0 0116 0zm-7 4a1 1 0 11-2 0 1 1 0 012 0zm-1-9a1 1 0 00-1 1v4a1 1 0 102 0V6a1 1 0 00-1-1z" clipRule="evenodd" />
            </svg>
            <div className="flex-1">
              <p className="font-bold text-sm sm:text-base">Analysis Error</p>
              <p className="text-sm mt-1 break-words">{analysisResult.error}</p>
            </div>
          </div>
        </div>
      );
    }
    
    const riskLevel = analysisResult.risk_score < 0.3 ? 'low' : 
                     analysisResult.risk_score < 0.7 ? 'medium' : 'high';
    
    return (
      <div className="space-y-6">
        {/* Risk Summary */}
        <div className={`p-4 rounded-lg mb-6 ${
          riskLevel === 'low' ? 'risk-low' : 
          riskLevel === 'medium' ? 'risk-medium' : 'risk-high'
        }`}>
          <div className="flex flex-col space-y-2">
            <div className="flex justify-between items-start">
              <div className="flex-1">
                <h3 className="text-lg font-bold">
                  {riskLevel === 'low' ? 'Low Risk' : 
                   riskLevel === 'medium' ? 'Medium Risk' : 'High Risk'}
                </h3>
                <p className="text-sm mt-1" style={{ opacity: 0.9 }}>
                  {analysisResult.decision || analysisResult.recommendation || 'Decision pending...'}
                </p>
              </div>
              <div className="flex items-center space-x-3">
                <div className="text-2xl font-bold">
                  {(analysisResult.risk_score * 100).toFixed(1)}%
                </div>
                <div 
                  className="w-3 h-3 rounded-full"
                  style={{ 
                    backgroundColor: riskLevel === 'low' ? '#059669' : 
                                   riskLevel === 'medium' ? '#d97706' : '#dc2626'
                  }}
                ></div>
              </div>
            </div>
          </div>
          
          {/* Risk Meter */}
          <div className="mt-4 w-full bg-white rounded-full h-3" style={{ opacity: 0.3 }}>
            <div 
              className="h-3 rounded-full transition-all duration-500"
              style={{ 
                width: `${analysisResult.risk_score * 100}%`,
                backgroundColor: riskLevel === 'low' ? '#059669' : 
                               riskLevel === 'medium' ? '#d97706' : '#dc2626'
              }}
            ></div>
          </div>
          
          {/* Additional Info */}
          {analysisResult.confidence && (
            <div className="mt-3 text-sm" style={{ opacity: 0.9 }}>
              Confidence: {analysisResult.confidence.toFixed(1)}%
            </div>
          )}
        </div>
        
        {/* Fraud Indicators */}
        {analysisResult.fraud_indicators?.length > 0 && (
          <div className="space-y-4">
            <h3 className="text-lg font-bold text-gray-800">Fraud Indicators</h3>
            <div className="space-y-3">
              {analysisResult.fraud_indicators.map((indicator, index) => (
                <div key={index} className="bg-gray-50 p-3 rounded-lg border-l-4 border-l-red-400">
                  <div className="flex items-start space-x-3">
                    <div className="flex-shrink-0 mt-1">
                      <div className={`w-3 h-3 rounded-full ${
                        indicator.severity === 'high' ? 'bg-red-500' :
                        indicator.severity === 'medium' ? 'bg-yellow-500' : 'bg-blue-500'
                      }`}></div>
                    </div>
                    <div className="flex-1 min-w-0">
                      <p className="text-sm font-medium text-gray-900 break-words">
                        {indicator.title || indicator.category || 'Fraud Indicator'}
                      </p>
                      <p className="text-sm text-gray-600 mt-1 break-words">
                        {indicator.description || indicator.message}
                      </p>
                      {indicator.recommendation && (
                        <p className="mt-2 text-sm text-gray-600 break-words">
                          <span className="font-medium">Recommendation:</span>{' '}
                          {indicator.recommendation}
                        </p>
                      )}
                      {indicator.risk_score && (
                        <div className="mt-2">
                          <span className="inline-flex items-center px-2 py-1 rounded-full text-xs font-medium bg-red-100 text-red-800">
                            Risk: {(indicator.risk_score * 100).toFixed(0)}%
                          </span>
                        </div>
                      )}
                    </div>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}
        
        {/* Model Scores */}
        {analysisResult.model_scores && (
          <div>
            <h3 className="text-lg font-bold text-gray-800 mb-3">Model Scores</h3>
            <div className="space-y-3 sm:grid sm:grid-cols-1 lg:grid-cols-2 sm:gap-4 sm:space-y-0">
              {Object.entries(analysisResult.model_scores).map(([model, score]) => (
                <div key={model} className="bg-gray-50 p-3 sm:p-4 rounded-lg border">
                  <div className="flex justify-between items-center mb-2">
                    <span className="text-sm sm:text-base font-medium capitalize">
                      {model.replace('_', ' ')}
                    </span>
                    <span className="text-sm font-medium text-gray-600">
                      {(score * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div className="w-full bg-gray-200 rounded-full h-2">
                    <div
                      className="h-2 rounded-full bg-blue-600 transition-all duration-300"
                      style={{ width: `${score * 100}%` }}
                    ></div>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    );
  };

  return (
    <div className="min-h-screen bg-gray-50 relative">
      {/* Loading Overlay */}
      {isSubmitting && (
        <div className="fixed inset-0 bg-black-50 flex items-center justify-center z-50">
          <div className="bg-white rounded-lg p-6 mx-4 max-w-sm w-full shadow">
            <div className="flex items-center space-x-3">
              <svg className="spinner h-6 w-6" style={{ color: '#2563eb' }} xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24">
                <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"></circle>
                <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
              </svg>
              <div>
                <p className="font-medium text-gray-900">Analyzing Application</p>
                <p className="text-sm text-gray-500">Please wait while we process your request...</p>
              </div>
            </div>
          </div>
        </div>
      )}
      
      {/* Header */}
      <header className="bg-white shadow-sm">
        <div className="container py-4">
          <div className="flex flex-col">
            <div>
              <h1 className="text-2xl font-bold text-gray-900 sm:text-3xl">
                Synthetic Fraud Detection
              </h1>
              <p className="mt-1 text-sm text-gray-500">
                Analyze applications for potential synthetic identity fraud
              </p>
            </div>
          </div>
        </div>
      </header>

      <main className="container py-4">
        {/* Test Scenarios */}
        <div className="mb-6">
          <h2 className="text-lg font-medium text-gray-900 mb-3">Test Scenarios</h2>
          {renderTestScenarios()}
        </div>

        {/* Mobile-first responsive layout */}
        <div className="grid grid-cols-1 space-y-6 lg-grid-cols-3" style={{ gap: '1.5rem' }}>
          {/* Form Section */}
          <div className="lg-col-span-2">
            <div className="card">
              <div className="card-header">
                <h3 className="text-lg font-medium text-gray-900">
                  Application Details
                </h3>
                <p className="mt-1 text-sm text-gray-500">
                  Enter the applicant's information to analyze for potential fraud.
                </p>
              </div>
              
              <form onSubmit={handleSubmit} className="card-body">
                {/* Personal Information Section */}
                <div className="mb-6">
                  <h4 className="text-base font-medium text-gray-900 mb-4">Personal Information</h4>
                  <div className="grid grid-cols-1 sm-grid-cols-2" style={{ gap: '1rem' }}>
                    {renderField('first_name', 'First Name', 'text', { required: true })}
                    {renderField('last_name', 'Last Name', 'text', { required: true })}
                    {renderField('dob', 'Date of Birth', 'date', { required: true })}
                    {renderField('ssn', 'SSN', 'text', { 
                      required: true,
                      placeholder: 'XXX-XX-XXXX',
                      pattern: '\\d{3}-\\d{2}-\\d{4}',
                      title: 'Please enter a valid SSN (XXX-XX-XXXX)'
                    })}
                  </div>
                </div>

                {/* Contact Information Section */}
                <div className="mb-6">
                  <h4 className="text-base font-medium text-gray-900 mb-4">Contact Information</h4>
                  <div className="grid grid-cols-1 sm-grid-cols-2" style={{ gap: '1rem' }}>
                    {renderField('email', 'Email', 'email', { required: true })}
                    {renderField('phone', 'Phone', 'tel', { 
                      required: true,
                      placeholder: 'XXX-XXX-XXXX',
                      pattern: '\\d{3}-\\d{3}-\\d{4}'
                    })}
                  </div>
                  <div className="mt-4">
                    {renderField('address', 'Address', 'text', { required: true })}
                  </div>
                </div>

                {/* Financial Information Section */}
                <div className="mb-6">
                  <h4 className="text-base font-medium text-gray-900 mb-4">Financial Information</h4>
                  <div className="grid grid-cols-1 sm-grid-cols-2" style={{ gap: '1rem' }}>
                    {renderField('application_amount', 'Loan Amount ($)', 'number', { 
                      required: true,
                      min: 1,
                      step: '0.01'
                    })}
                    {renderField('income', 'Annual Income ($)', 'number', { 
                      required: true,
                      min: 0,
                      step: '0.01'
                    })}
                  </div>
                </div>

                {/* Technical Information Section */}
                <div className="mb-6">
                  <h4 className="text-base font-medium text-gray-900 mb-4">Technical Information</h4>
                  <div className="grid grid-cols-1">
                    {renderField('ip_address', 'IP Address', 'text', { 
                      required: true,
                      placeholder: '192.168.1.1'
                    })}
                  </div>
                </div>

                {/* Submit Button */}
                <div className="mt-6 pt-6 border-t border-gray-200">
                  <div className="flex justify-end">
                    <button
                      type="submit"
                      disabled={isSubmitting || !isFormValid()}
                      className={`btn w-full ${
                        isSubmitting || !isFormValid()
                          ? 'btn-secondary'
                          : 'btn-primary'
                      }`}
                      style={{ 
                        opacity: isSubmitting || !isFormValid() ? 0.5 : 1,
                        cursor: isSubmitting || !isFormValid() ? 'not-allowed' : 'pointer'
                      }}
                    >
                      {isSubmitting ? (
                        <div className="flex items-center justify-center">
                          <svg className="spinner w-5 h-5 mr-3" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24">
                            <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"></circle>
                            <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
                          </svg>
                          Analyzing...
                        </div>
                      ) : (
                        'Analyze Application'
                      )}
                    </button>
                  </div>
                </div>
              </form>
            </div>
          </div>

          {/* Results Section */}
          <div className="lg-col-span-1">
            <div className="card sticky">
              <div className="card-header">
                <h3 className="text-lg font-medium text-gray-900">
                  Analysis Results
                </h3>
                <p className="mt-1 text-sm text-gray-500">
                  Review the fraud analysis and risk assessment.
                </p>
              </div>
              
              <div className="card-body">
                {analysisResult ? (
                  renderResults()
                ) : (
                  <div className="text-center py-8">
                    <svg
                      className="mx-auto h-12 w-12 text-gray-500"
                      fill="none"
                      viewBox="0 0 24 24"
                      stroke="currentColor"
                    >
                      <path
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        strokeWidth={1}
                        d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z"
                      />
                    </svg>
                    <h3 className="mt-2 text-sm font-medium text-gray-900">
                      No analysis yet
                    </h3>
                    <p className="mt-1 text-sm text-gray-500">
                      Submit the form to analyze for potential fraud.
                    </p>
                  </div>
                )}
              </div>
            </div>
          </div>
        </div>
      </main>

      <footer className="bg-white mt-8 border-t border-gray-200">
        <div className="container py-6">
          <p className="text-center text-sm text-gray-500">
            &copy; {new Date().getFullYear()} Synthetic Fraud Detection System
          </p>
          {/* Development breakpoint indicator - remove in production */}
          {process.env.NODE_ENV === 'development' && (
            <div 
              className="fixed z-50 text-xs px-2 py-1 rounded text-white"
              style={{ 
                bottom: '1rem', 
                left: '1rem', 
                backgroundColor: 'rgba(0, 0, 0, 0.75)' 
              }}
            >
              <span className="sm-hidden">XS</span>
              <span className="hidden sm-block">SM+</span>
            </div>
          )}
        </div>
      </footer>
    </div>
  );
};

export default App;
