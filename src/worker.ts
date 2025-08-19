import { Worker } from 'bullmq';
import { sendEmailProcessor } from './processors/jobs/email.processor';
import envConfig from './config/env.config';
import { EmailJobData } from './core/types/email.types';

// Initialize a Worker that listens to the email queue
new Worker<EmailJobData>('email-queue', sendEmailProcessor, {
  connection: {
    host: envConfig.redisHost || '127.0.0.1',
    port: Number(envConfig.redisPort) || 6379,
    password: envConfig?.redisPassword ?? "",
  },
});

console.log('🔧 Email worker started and listening for jobs...'); 