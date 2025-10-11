import React, { useEffect, useState } from 'react';

const api = async (path, opts={}) => {
  const res = await fetch(path, {
    headers: { 'Content-Type': 'application/json' },
    ...opts
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
};

export default function App() {
  const [identities, setIdentities] = useState([]);
  const [form, setForm] = useState({
    name: '', email: '', ssn: '', phone: '',
    amount: 100, income: 5000, age: 30,
    num_prior_frauds: 0, ip_risk_score: 0.2, device_trust_score: 0.7,
    email_domain_risk: 0.2, velocity_last_24h: 0, country_mismatch: false
  });
  const [errors, setErrors] = useState({});
  const [result, setResult] = useState(null);
  const [health, setHealth] = useState(null);

  useEffect(() => {
    api('/api/health').then(setHealth).catch(()=>{});
    api('/api/get-test-identities').then(setIdentities).catch(()=>{});
  }, []);

  const handleChange = (e) => {
    const { name, value, type, checked } = e.target;
    setForm(prev => ({ ...prev, [name]: type === 'checkbox' ? checked : value }));
  };

  const validate = async (name, value) => {
    try {
      const data = await api('/api/validate-field', { method: 'POST', body: JSON.stringify({ name, value }) });
      setErrors(prev => ({ ...prev, [name]: data.errors }));
    } catch (e) {}
  };

  const analyze = async () => {
    setResult(null);
    try {
      const payload = { ...form, amount: parseFloat(form.amount), income: parseFloat(form.income), age: parseFloat(form.age) };
      const data = await api('/api/analyze-application', { method: 'POST', body: JSON.stringify(payload) });
      setResult(data);
    } catch (e) {
      setResult({ error: e.message });
    }
  };

  const loadIdentity = (idx) => setForm(prev => ({ ...prev, ...identities[idx] }));

  return (
    <div className="container">
      <h1>🕵️ Synthetic Fraud Detection</h1>
      <p style={{opacity: 0.8, marginBottom: 16}}>Status: {health ? 'Backend healthy ✅' : 'Checking…'}</p>

      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 16 }}>
        <div className="card">
          <h3>Applicant Info</h3>
          <label>Name</label>
          <input name="name" value={form.name} onChange={handleChange} />

          <label>Email</label>
          <input name="email" value={form.email} onChange={(e)=>{ handleChange(e); validate('email', e.target.value); }} />
          {errors.email && errors.email.length > 0 && <small style={{color:'#f87171'}}>{errors.email.join(', ')}</small>}

          <label>SSN</label>
          <input name="ssn" value={form.ssn} onChange={(e)=>{ handleChange(e); validate('ssn', e.target.value); }} />
          {errors.ssn && errors.ssn.length > 0 && <small style={{color:'#f87171'}}>{errors.ssn.join(', ')}</small>}

          <label>Phone</label>
          <input name="phone" value={form.phone} onChange={(e)=>{ handleChange(e); validate('phone', e.target.value); }} />
          {errors.phone && errors.phone.length > 0 && <small style={{color:'#f87171'}}>{errors.phone.join(', ')}</small>}

          <label>Amount</label>
          <input type="number" name="amount" value={form.amount} onChange={(e)=>{ handleChange(e); validate('amount', e.target.value); }} />

          <label>Income</label>
          <input type="number" name="income" value={form.income} onChange={handleChange} />

          <label>Age</label>
          <input type="number" name="age" value={form.age} onChange={handleChange} />

          <label>Prior Frauds</label>
          <input type="number" name="num_prior_frauds" value={form.num_prior_frauds} onChange={handleChange} />

          <label><input type="checkbox" name="country_mismatch" checked={form.country_mismatch} onChange={handleChange} /> Country mismatch</label>

          <button className="btn-primary" onClick={analyze}>Analyze</button>
        </div>

        <div className="card">
          <h3>Device/Network Signals</h3>
          <label>IP Risk Score (0-1)</label>
          <input type="number" step="0.01" min="0" max="1" name="ip_risk_score" value={form.ip_risk_score} onChange={handleChange} />
          <label>Device Trust Score (0-1)</label>
          <input type="number" step="0.01" min="0" max="1" name="device_trust_score" value={form.device_trust_score} onChange={handleChange} />
          <label>Email Domain Risk (0-1)</label>
          <input type="number" step="0.01" min="0" max="1" name="email_domain_risk" value={form.email_domain_risk} onChange={handleChange} />
          <label>Txn Velocity (last 24h)</label>
          <input type="number" name="velocity_last_24h" value={form.velocity_last_24h} onChange={handleChange} />

          <h4 style={{marginTop: 12}}>Load Example</h4>
          <div style={{ display: 'flex', gap: 8 }}>
            {identities.map((id, idx) => (
              <button key={idx} className="btn-secondary" onClick={()=>loadIdentity(idx)}>
                {id.name}
              </button>
            ))}
          </div>
        </div>
      </div>

      <div className="card">
        <h3>Decision</h3>
        {result ? (
          result.error ? <p style={{color:'#f87171'}}>Error: {result.error}</p> : (
            <div>
              <p>Risk Score: <b>{result.risk_score?.toFixed(3)}</b></p>
              <p>Decision: <b>{result.decision}</b></p>
              <ul style={{marginTop: 8}}>
                {result.explanations?.map((e, i)=> <li key={i}>{e}</li>)}
              </ul>
            </div>
          )
        ) : <p>Run analysis to see results.</p>}
      </div>
    </div>
  );
}
