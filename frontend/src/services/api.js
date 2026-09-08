import axios from 'axios';

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000/api/v1';

export const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 30000,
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
    });
    return response.data;
  },
};
