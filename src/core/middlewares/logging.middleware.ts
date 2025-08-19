import { Request, Response, NextFunction } from 'express';
import { v4 as uuidv4 } from 'uuid';
import { logger } from '../../utils/utils.logger';

export interface RequestWithLogger extends Request {
  logger: typeof logger;
  requestId: string;
}

export const loggingMiddleware = (req: Request, res: Response, next: NextFunction) => {
  const startTime = Date.now();
  const requestId = uuidv4();

  console.log("req.context:", req.context);
  console.log("req.context.user.userId:", req.context?.user);
  
  const requestWithLogger = req as RequestWithLogger;
  requestWithLogger.requestId = requestId;
  
  const context = {
    requestId,
    method: req.method,
    url: req.url,
    ip: req.ip || req.connection.remoteAddress,
    userAgent: req.get('user-agent'),
    userId: req.context?.user?.userId ?? "Anonymous", // Assuming user is attached by auth middleware
    sessionId: req.context?.sessionId ?? "Anonymous"
  };

  logger.runWithContext(context, () => {
    requestWithLogger.logger = logger;
    
    logger.info('Request started', {
      method: req.method,
      url: req.url,
      query: req.query,
      contentType: req.get('content-type')
    });

    const originalSend = res.send;
    res.send = function(body: any) {
      const duration = Date.now() - startTime;
      logger.logRequest(req, res, duration);
      return originalSend.call(this, body);
    };

    next();
  });
};
