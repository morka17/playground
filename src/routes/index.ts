import { Router } from 'express';
import healthRoutes from './healthRoutes';

const router = Router();

// Mount route modules
router.use('/api', healthRoutes);

// Root endpoint
router.get('/', (req, res) => {
  res.json({
    success: true,
    message: 'Welcome to API Sparkbook v1',
    data: {
      version: '1.0.0',
      documentation: '/api/info'
    }
  });
});

export default router;
