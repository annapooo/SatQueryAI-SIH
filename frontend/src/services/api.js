import axios from 'axios';

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000/api/v1';

export const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 120000,
  headers: {
    'Content-Type': 'application/json',
  },
});

export const apiService = {
  getHealth: async () => {
    const response = await apiClient.get('/health');
    return response.data;
  },

  getModelsAndTools: async () => {
    const response = await apiClient.get('/models');
    return response.data;
  },

  validateQuery: async (query, imagePaths = []) => {
    const response = await apiClient.post('/validate', {
      query,
      image_paths: imagePaths,
    });
    return response.data;
  },

  analyzeQuery: async (query, imagePaths = []) => {
    const response = await apiClient.post('/analyze', {
      query,
      image_paths: imagePaths,
    }, {
      timeout: 120000,
    });
    return response.data;
  },

  analyzeUpload: async (query, files) => {
    const formData = new FormData();
    formData.append('query', query);
    files.forEach((file) => formData.append('files', file));

    const response = await apiClient.post('/analyze/upload', formData, {
      headers: { 'Content-Type': undefined },
      timeout: 120000,
    });
    return response.data;
  },

  getBigEarthNetStatus: async () => {
    const response = await apiClient.get('/datasets/bigearthnet/status');
    return response.data;
  },

  getBigEarthNetInfo: async () => {
    const response = await apiClient.get('/datasets/bigearthnet/info');
    return response.data;
  },

  getVQAStatus: async () => {
    const response = await apiClient.get('/models/vqa/status');
    return response.data;
  },
};
