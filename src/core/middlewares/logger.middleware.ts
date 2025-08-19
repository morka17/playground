import { Request, Response, NextFunction } from 'express';
import { logger } from '../../utils/utils.logger';

export const errorLoggingMiddleware = (
  error: Error,
  req: Request,
  res: Response,
  next: NextFunction
) => {
  logger.logError(error, req);
  
  // Don't expose internal errors in production
  if (process.env.NODE_ENV === 'production') {
    res.status(500).json({
      error: 'Internal Server Error',
      requestId: (req as any).requestId
    });
  } else {
    res.status(500).json({
      error: error.message,
      stack: error.stack,
      requestId: (req as any).requestId
    });
  }
};
