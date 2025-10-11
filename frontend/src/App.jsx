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
    const isValid = touched[name] && !errors[name];
    
    return (
      <div className="mb-4">
        <label className="block text-sm font-medium text-gray-700 mb-1">
          {label}
          {options.required && <span className="text-red-500">*</span>}
        </label>
        <input
          type={type}
          name={name}
          value={form[name]}
          onChange={handleChange}
          onBlur={handleBlur}
          className={`w-full px-3 py-2 border rounded-md shadow-sm focus:outline-none focus:ring-2 focus:ring-blue-500 ${
            hasError
              ? 'border-red-500'
              : isValid
              ? 'border-green-500'
              : 'border-gray-300'
          }`}
          disabled={isSubmitting}
          {...options}
        />
        {hasError && (
          <p className="mt-1 text-sm text-red-600">{errors[name]}</p>
        )}
      </div>
    );
  };

  // Render test scenario buttons
  const renderTestScenarios = () => {
    if (isLoading) return <div className="text-gray-500">Loading test scenarios...</div>;
    
    return (
      <div className="flex flex-wrap gap-2 mb-6">
        <button
          type="button"
          onClick={() => loadScenario({
            first_name: 'John',
            last_name: 'Doe',
            ssn: '123-45-6789',
            email: 'john.doe@example.com',
            phone: '555-123-4567',
            address: '123 Main St, Anytown, USA',
            dob: '1985-05-15',
            application_amount: '2500',
            income: '75000',
            ip_address: '192.168.1.1',
          })}
          className="px-4 py-2 text-sm font-medium text-white bg-blue-600 rounded-md hover:bg-blue-700 focus:outline-none focus:ring-2 focus:ring-offset-2 focus:ring-blue-500"
        >
          Load Legitimate Example
        </button>
        
        <button
          type="button"
          onClick={() => loadScenario({
            first_name: 'James',
            last_name: 'Smith',
            ssn: '111-22-3333',
            email: 'james@tempmail.com',
            phone: '555-987-6543',
            address: '456 Fake St, Nowhere, USA',
            dob: '1995-12-31',
            application_amount: '10000',
            income: '500000',
            ip_address: '104.28.244.1',
          })}
          className="px-4 py-2 text-sm font-medium text-white bg-red-600 rounded-md hover:bg-red-700 focus:outline-none focus:ring-2 focus:ring-offset-2 focus:ring-red-500"
        >
          Load Synthetic Example
        </button>
      </div>
    );
  };

  // Render analysis results
  const renderResults = () => {
    if (!analysisResult) return null;
    
    if (analysisResult.error) {
      return (
        <div className="p-4 mb-6 text-red-700 bg-red-100 border-l-4 border-red-500">
          <p className="font-bold">Error</p>
          <p>{analysisResult.error}</p>
        </div>
      );
    }
    
    const riskLevel = analysisResult.risk_score < 0.3 ? 'low' : 
                     analysisResult.risk_score < 0.7 ? 'medium' : 'high';
    
    return (
      <div className="space-y-6">
        {/* Risk Summary */}
        <div className={`p-4 rounded-lg ${RISK_COLORS[riskLevel]}`}>
          <div className="flex justify-between items-center">
            <div>
              <h3 className="text-lg font-bold">
                {riskLevel === 'low' ? 'Low Risk' : 
                 riskLevel === 'medium' ? 'Medium Risk' : 'High Risk'}
              </h3>
              <p className="text-sm opacity-90">
                {analysisResult.decision || 'Decision pending...'}
              </p>
            </div>
            <div className="text-2xl font-bold">
              {(analysisResult.risk_score * 100).toFixed(1)}%
            </div>
          </div>
          
          {/* Risk Meter */}
          <div className="mt-4 w-full bg-gray-200 rounded-full h-2.5">
            <div 
              className={`h-2.5 rounded-full ${
                riskLevel === 'low' ? 'bg-green-500' : 
                riskLevel === 'medium' ? 'bg-yellow-500' : 'bg-red-500'
              }`}
              style={{ width: `${analysisResult.risk_score * 100}%` }}
            ></div>
          </div>
        </div>
        
        {/* Fraud Indicators */}
        {analysisResult.fraud_indicators?.length > 0 && (
          <div className="space-y-4">
            <h3 className="text-lg font-bold text-gray-800">Fraud Indicators</h3>
            <div className="space-y-2">
              {analysisResult.fraud_indicators.map((indicator, index) => (
                <div key={index} className="flex items-start">
                  <div className="flex-shrink-0 mt-1">
                    <div className={`w-3 h-3 rounded-full ${
                      indicator.severity === 'high' ? 'bg-red-500' :
                      indicator.severity === 'medium' ? 'bg-yellow-500' : 'bg-blue-500'
                    }`}></div>
                  </div>
                  <div className="ml-3">
                    <p className="text-sm font-medium text-gray-900">
                      {indicator.title}
                    </p>
                    <p className="text-sm text-gray-600">
                      {indicator.description}
                    </p>
                    {indicator.recommendation && (
                      <p className="mt-1 text-sm text-gray-600">
                        <span className="font-medium">Recommendation:</span>{' '}
                        {indicator.recommendation}
                      </p>
                    )}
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
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              {Object.entries(analysisResult.model_scores).map(([model, score]) => (
                <div key={model} className="bg-white p-4 rounded-lg shadow">
                  <div className="flex justify-between items-center mb-2">
                    <span className="font-medium capitalize">{model.replace('_', ' ')}</span>
                    <span className="text-sm font-medium">
                      {(score * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div className="w-full bg-gray-200 rounded-full h-2">
                    <div
                      className="h-2 rounded-full bg-blue-600"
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
    <div className="min-h-screen bg-gray-50">
      {/* Header */}
      <header className="bg-white shadow">
        <div className="max-w-7xl mx-auto py-6 px-4 sm:px-6 lg:px-8">
          <h1 className="text-3xl font-bold text-gray-900">Synthetic Fraud Detection</h1>
          <p className="mt-1 text-sm text-gray-500">
            Analyze applications for potential synthetic identity fraud
          </p>
        </div>
      </header>

      <main className="max-w-7xl mx-auto py-6 sm:px-6 lg:px-8">
        {/* Test Scenarios */}
        <div className="mb-8">
          <h2 className="text-lg font-medium text-gray-900 mb-3">Test Scenarios</h2>
          {renderTestScenarios()}
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* Left Column - Form */}
          <div className="lg:col-span-2">
            <div className="bg-white shadow overflow-hidden sm:rounded-lg">
              <div className="px-4 py-5 border-b border-gray-200 sm:px-6">
                <h3 className="text-lg leading-6 font-medium text-gray-900">
                  Application Details
                </h3>
                <p className="mt-1 text-sm text-gray-500">
                  Enter the applicant's information to analyze for potential fraud.
                </p>
              </div>
              
              <form onSubmit={handleSubmit} className="p-6 space-y-6">
                <div className="grid grid-cols-1 gap-6 sm:grid-cols-2">
                  {renderField('first_name', 'First Name', 'text', { required: true })}
                  {renderField('last_name', 'Last Name', 'text', { required: true })}
                  {renderField('ssn', 'SSN', 'text', { 
                    required: true,
                    placeholder: 'XXX-XX-XXXX',
                    pattern: '\\d{3}-\\d{2}-\\d{4}',
                    title: 'Please enter a valid SSN (XXX-XX-XXXX)'
                  })}
                  {renderField('email', 'Email', 'email', { required: true })}
                  {renderField('phone', 'Phone', 'tel', { 
                    required: true,
                    placeholder: 'XXX-XXX-XXXX',
                    pattern: '\\d{3}-\\d{3}-\\d{4}'
                  })}
                  {renderField('dob', 'Date of Birth', 'date', { required: true })}
                  {renderField('address', 'Address', 'text', { required: true })}
                  {renderField('ip_address', 'IP Address', 'text', { 
                    required: true,
                    placeholder: '192.168.1.1'
                  })}
                  {renderField('application_amount', 'Loan Amount', 'number', { 
                    required: true,
                    min: 1,
                    step: '0.01'
                  })}
                  {renderField('income', 'Annual Income', 'number', { 
                    required: true,
                    min: 0,
                    step: '0.01'
                  })}
                </div>

                <div className="flex justify-end">
                  <button
                    type="submit"
                    disabled={isSubmitting || !isFormValid()}
                    className={`px-6 py-2 border border-transparent rounded-md shadow-sm text-base font-medium text-white ${
                      isSubmitting || !isFormValid()
                        ? 'bg-gray-400 cursor-not-allowed'
                        : 'bg-blue-600 hover:bg-blue-700 focus:outline-none focus:ring-2 focus:ring-offset-2 focus:ring-blue-500'
                    }`}
                  >
                    {isSubmitting ? 'Analyzing...' : 'Analyze Application'}
                  </button>
                </div>
              </form>
            </div>
          </div>

          {/* Right Column - Results */}
          <div>
            <div className="bg-white shadow overflow-hidden sm:rounded-lg">
              <div className="px-4 py-5 border-b border-gray-200 sm:px-6">
                <h3 className="text-lg leading-6 font-medium text-gray-900">
                  Analysis Results
                </h3>
                <p className="mt-1 text-sm text-gray-500">
                  Review the fraud analysis and risk assessment.
                </p>
              </div>
              
              <div className="p-6">
                {analysisResult ? (
                  renderResults()
                ) : (
                  <div className="text-center py-8">
                    <svg
                      className="mx-auto h-12 w-12 text-gray-400"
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

      <footer className="bg-white mt-12 border-t border-gray-200">
        <div className="max-w-7xl mx-auto py-6 px-4 sm:px-6 lg:px-8">
          <p className="text-center text-sm text-gray-500">
            &copy; {new Date().getFullYear()} Synthetic Fraud Detection System
          </p>
        </div>
      </footer>
    </div>
  );
};

export default App;
