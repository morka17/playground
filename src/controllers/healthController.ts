import { Request, Response } from 'express';
import { ApiResponse } from '../types';

export const healthCheck = (req: Request, res: Response<ApiResponse>): void => {
  res.status(200).json({
    success: true,
    message: 'Server is running successfully',
    data: {
      timestamp: new Date().toISOString(),
      uptime: process.uptime(),
      environment: process.env.NODE_ENV || 'development'
    }
  });
};

export const apiInfo = (req: Request, res: Response<ApiResponse>): void => {
  res.status(200).json({
    success: true,
    message: 'API Sparkbook v1',
    data: {
      version: '1.0.0',
      description: 'Node.js TypeScript Express API with WebSocket support',
      endpoints: {
        health: '/api/health',
        info: '/api/info'
      }
    }
  });
};
